import asyncio
import logging
import os
import pickle
import time
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import hashlib
import numpy as np
from river import anomaly, compose, drift, metrics, preprocessing, stats

# ------------------------ Logging de base ------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ------------------------ Dataclasses ------------------------
@dataclass
class MLDecision:
    """Pure ML-based decision without health rules."""
    status: str
    confidence: float
    reasoning: str
    anomalies: Dict[str, float]
    recommended_actions: List[str]
    metadata: Dict[str, Any]


# ------------------------ Utilitaires ------------------------
class EWMean:
    """Exponential Weighted Mean pour baselines lissées."""
    __slots__ = ('alpha', 'm', 'init')

    def __init__(self, alpha=0.05):
        self.alpha = float(alpha)
        self.m = 0.0
        self.init = False

    def update(self, x: float):
        if not np.isfinite(x):
            return
        if not self.init:
            self.m = float(x)
            self.init = True
        else:
            self.m = (1 - self.alpha) * self.m + self.alpha * float(x)

    def get(self) -> float:
        return float(self.m) if self.init else np.nan


def is_finite(x: Any) -> bool:
    try:
        return np.isfinite(float(x))
    except Exception:
        return False


# ------------------------ Système AIOps ------------------------
class AIOpsMLSystem:
    """AIOps monitor using only ML models, no business rules."""

    def __init__(self, prometheus_url: str = "http://localhost:9090"):
        # Dynamic log level
        lvl = os.getenv('LOG_LEVEL', 'INFO').upper()
        logging.getLogger().setLevel(getattr(logging, lvl, logging.INFO))

        self.prometheus_url = prometheus_url
        self.monitoring_interval = int(os.getenv('MONITORING_INTERVAL', '10'))
        self.is_running = False
        self.observation_count = 0

        # Autosave
        self.autosave_interval = int(os.getenv('AUTOSAVE_INTERVAL', '300'))
        self.model_save_path = os.getenv('MODEL_SAVE_PATH', 'aiops_ml_model.pkl')
        self.last_save_time = time.time()
        self.autosave_every_obs = int(os.getenv('AUTOSAVE_EVERY_OBS', '50'))

        # NOUVEAU : Mode fresh start pour éviter les modèles corrompus
        self.force_fresh_start = os.getenv('AIOPS_FRESH_START', '0').lower() in {'1', 'true', 'yes'}
        if self.force_fresh_start:
            if os.path.exists(self.model_save_path):
                backup_path = f"{self.model_save_path}.corrupt.backup"
                os.replace(self.model_save_path, backup_path)
                logger.warning(f"🔄 Fresh start forcé - Modèle sauvé en {backup_path}")

        # Feature selection
        def _parse_list(name: str):
            val = os.getenv(name, '')
            return {s.strip() for s in val.split(',') if s.strip()}

        self.feature_allowlist = _parse_list('AIOPS_FEATURE_ALLOWLIST')
        self.feature_denylist = _parse_list('AIOPS_FEATURE_DENYLIST')

        # ML configuration
        self.history_size = int(os.getenv('HISTORY_SIZE', '200'))
        self.recent_history = deque(maxlen=self.history_size)
        self.last_corr_pairs = []
        self.last_metric_drifts = []

        # Warm start
        self.do_warm_start = os.getenv('WARM_START', '0').lower() in {'1', 'true', 'yes'}
        self.warm_start_days = int(os.getenv('WARM_START_DAYS', '35'))
        self.warm_start_step = os.getenv('WARM_START_STEP', '5m')

        # ML thresholds ajustés pour plus de sensibilité
        self.ml_threshold_low = float(os.getenv('ML_THRESHOLD_LOW', '0.15'))     # Réduit de 0.2
        self.ml_threshold_medium = float(os.getenv('ML_THRESHOLD_MEDIUM', '0.35'))  # Réduit de 0.4
        self.ml_threshold_high = float(os.getenv('ML_THRESHOLD_HIGH', '0.60'))      # Réduit de 0.7

        # Prometheus collector
        self.prometheus_collector = None
        try:
            from prometheus_collector import PrometheusCollector
            self.prometheus_collector = PrometheusCollector(self.prometheus_url)
            logger.info(f"Using Prometheus metrics at {self.prometheus_url}")
        except Exception as e:
            raise RuntimeError(f"Failed to init Prometheus collector: {e}")

        # Anomaly detectors
        # Make ADWIN more sensitive
        self._adwin_delta = float(os.getenv('ADWIN_DELTA', '0.001'))
        self.anomaly_detectors = self._initialize_anomaly_detectors()

        # Per-metric online stats
        self.metric_stats = defaultdict(lambda: {
            'mean': stats.Mean(),
            'var': stats.Var(),
            'min': stats.Min(),
            'max': stats.Max(),
            'q90': stats.Quantile(q=0.90),
            'q95': stats.Quantile(q=0.95),
            'q99': stats.Quantile(q=0.99),
        })

        # Baselines (EMA) + variantes
        self.use_seasonal_baseline = os.getenv('SEASONAL_BASELINE', '1').lower() in {'1', 'true', 'yes'}
        self.use_weekly_baseline = os.getenv('WEEKLY_BASELINE', '1').lower() in {'1', 'true', 'yes'}
        self.use_daytype_baseline = os.getenv('DAYTYPE_BASELINE', '1').lower() in {'1', 'true', 'yes'}
        self.baseline_alpha = float(os.getenv('BASELINE_ALPHA', '0.05'))
        self.baseline_update_max_score = float(os.getenv('BASELINE_UPDATE_MAX_SCORE', '0.4'))

        self.baseline_by_hour = defaultdict(lambda: [EWMean(self.baseline_alpha) for _ in range(24)])
        self.baseline_by_wd_hour = defaultdict(lambda: [[EWMean(self.baseline_alpha) for _ in range(24)] for _ in range(7)])
        self.baseline_by_daytype = defaultdict(lambda: {
            'weekday': [EWMean(self.baseline_alpha) for _ in range(24)],
            'weekend': [EWMean(self.baseline_alpha) for _ in range(24)],
            'holiday': [EWMean(self.baseline_alpha) for _ in range(24)],
        })

        # Jours spéciaux
        self.holidays = set()
        holidays_env = os.getenv('HOLIDAYS', '')
        for d in (s.strip() for s in holidays_env.split(',') if s.strip()):
            self.holidays.add(d)

        # Trend features
        self.use_trend_features = os.getenv('TREND_FEATURES', '1').lower() in {'1', 'true', 'yes'}
        self.ewma_alpha_short = float(os.getenv('EWMA_ALPHA_SHORT', '0.3'))
        self.ewma_alpha_long = float(os.getenv('EWMA_ALPHA_LONG', '0.05'))
        self.metric_ewma = {}

        # Lag features
        self.use_lag_features = os.getenv('LAG_FEATURES', '1').lower() in {'1', 'true', 'yes'}
        self.lag_offsets = tuple(
            int(x) for x in os.getenv('LAG_OFFSETS', '1,3,6').split(',') if x.strip().isdigit()
        ) or (1, 3, 6)
        self.robust_window = int(os.getenv('ROBUST_WINDOW', '200'))
        self.metric_history = defaultdict(
            lambda: deque(maxlen=max(self.robust_window, max(10, (max(self.lag_offsets, default=6) * 4))))
        )

        # Hampel filter (spikes)
        self.hampel_window = int(os.getenv('HAMPEL_WINDOW', '13'))
        self.hampel_k = float(os.getenv('HAMPEL_K', '3.0'))
        self.hampel_hist = defaultdict(lambda: deque(maxlen=self.hampel_window))

        # Hash projection
        self.use_hash_proj = os.getenv('USE_HASH_PROJ', '1').lower() in {'1', 'true', 'yes'}
        self.hash_dims = int(os.getenv('HASH_DIMS', '64'))
        self._hash = lambda s: int(hashlib.md5(s.encode('utf-8')).hexdigest(), 16)

        # Weighted ensemble
        self.ensemble_lambda = float(os.getenv('ENSEMBLE_LAMBDA', '0.05'))
        self.ensemble_high_thr = float(os.getenv('ENSEMBLE_HIGH_THR', '0.8'))
        self.detector_list = ['halfspace_trees', 'isolation_like', 'statistical', 'robust', 'hampel']
        self.detector_stats = {d: {'ema': 0.0, 'ema2': 0.0, 'high_rate': 0.0} for d in self.detector_list}

        # ML history window
        self.ml_hist_maxlen = int(os.getenv('ML_HIST_MAXLEN', '500'))
        self.ml_conf_hist = deque(maxlen=self.ml_hist_maxlen)
        self._last_avg_score = 0.0

        # User-friendly logs
        self.user_friendly_logs = os.getenv('USER_FRIENDLY_LOGS', '1').lower() in {'1', 'true', 'yes'}
        self.lang = os.getenv('AIOPS_LANGUAGE', 'fr').lower()

        # Explicabilité & latest_decision
        self.explain_topk = int(os.getenv('EXPLAIN_TOPK', '5'))
        self.cf_target = float(os.getenv('CF_TARGET', '0.35'))
        self.cf_steps = int(os.getenv('CF_STEPS', '8'))
        self.explain_expected = os.getenv('EXPLAIN_EXPECTED', 'ensemble').lower()  # 'model' | 'ensemble'

        fields_env = os.getenv('LATEST_DECISION_FIELDS', '')
        self.latest_decision_fields = [f.strip() for f in fields_env.split(',') if f.strip()] or [
            'timestamp','status','score','weights','top_influencers','counterfactuals',
            'recommended_actions','drift','metric_drifts','correlations','anomaly_metrics'
        ]
        self.latest_decision_style = os.getenv('LATEST_DECISION_STYLE', 'compact').lower()
        self.latest_decision = {}

        # >>> NOUVEAU : inclusion des métriques brutes dans latest_decision
        self.latest_include_raw = os.getenv('LATEST_INCLUDE_RAW', '1').lower() in {'1', 'true', 'yes'}
        self.latest_raw_metrics_count = int(os.getenv('LATEST_RAW_METRICS_COUNT', '41'))

        # Cold-start handling and confidence gating
        self.cold_start_grace_obs = int(os.getenv('COLD_START_GRACE_OBS', '50'))
        self.min_metrics_for_confident = int(os.getenv('MIN_METRICS_FOR_CONFIDENT', '8'))

        # --- Chemins JSON absolus ---
        self.base_dir = Path(__file__).resolve().parent
        self.latest_json_path = os.getenv('LATEST_DECISION_JSON_PATH', str(self.base_dir / 'latest_decision.json'))
        self.latest_ndjson_path = os.getenv('LATEST_DECISION_NDJSON_PATH', '')  # optionnel
        self.dashboard_json_path = os.getenv('DASHBOARD_JSON_PATH', str(self.base_dir / 'dashboard.json'))
        self.dashboard_timeseries_len = int(os.getenv('DASHBOARD_TS_LEN', '200'))
        self.dashboard_max_raw = int(os.getenv('DASHBOARD_MAX_RAW', '256'))

        # NOUVEAU : Intégration avec fichier enrichi du collecteur
        self.enhanced_file_path = os.getenv('ENHANCED_DECISION_PATH', str(self.base_dir / 'latest_decision_enhanced.json'))
        self.use_enhanced_integration = os.getenv('USE_ENHANCED_INTEGRATION', '1').lower() in {'1', 'true', 'yes'}

        logger.info(
            f"JSON paths → latest={self.latest_json_path or '(disabled)'} | "
            f"ndjson={self.latest_ndjson_path or '(disabled)'} | "
            f"dashboard={self.dashboard_json_path or '(disabled)'} | "
            f"enhanced={self.enhanced_file_path or '(disabled)'}"
        )

        # Exposed state
        self.last_result = None
        self.last_user_message = None
        self.anomalies_history = deque(maxlen=100)
        self.last_ml_influencers = []

        # Calibration des scores par détecteur (p10-p90)
        self.calib_stats = defaultdict(
            lambda: {'p10': stats.Quantile(0.10), 'p90': stats.Quantile(0.90)}
        )

        logger.info("AIOps ML-only system ready")
        logger.info(f"Prometheus: {self.prometheus_url}")
        logger.info(f"Interval: {self.monitoring_interval}s | Autosave: {self.autosave_interval}s → {self.model_save_path}")

        self.load_model_state()

        # Warm start protégé
        if self.do_warm_start and self.warm_start_days > 0:
            if hasattr(self.prometheus_collector, 'get_historical_metrics'):
                try:
                    self._warm_start(days=self.warm_start_days, step=self.warm_start_step)
                except Exception as e:
                    logger.warning(f"Warm-start failed: {e}")
            else:
                logger.warning("Warm-start disabled: PrometheusCollector has no get_historical_metrics()")

        # Configuration de l'intégration enrichie
        if self.use_enhanced_integration:
            self.setup_enhanced_monitoring()

        # JSON placeholders au démarrage
        self._ensure_json_files_exist()

    # ------------------------ Aides ------------------------
    def _ema_update(self, old: float, new: float, lam: float) -> float:
        return (1 - lam) * old + lam * new

    def _daytype(self, dt: datetime) -> str:
        d = dt.date().isoformat()
        if d in self.holidays:
            return 'holiday'
        wd = dt.weekday()
        return 'weekend' if wd >= 5 else 'weekday'

    def _hash_project(self, x: Dict[str, float]) -> Dict[str, float]:
        if not self.use_hash_proj or self.hash_dims <= 0:
            return x
        proj = np.zeros(self.hash_dims, dtype=float)
        for k, v in x.items():
            if not np.isfinite(v):
                continue
            idx = self._hash(k) % self.hash_dims
            sign = 1.0 if ((self._hash(k + '#sign') & 1) == 0) else -1.0
            proj[idx] += sign * float(v)
        return {f'hp.{i}': float(proj[i]) for i in range(self.hash_dims)}

    def _hampel_z(self, series: List[float], x: float) -> float:
        if len(series) < max(5, self.hampel_window // 2):
            return 0.0
        arr = np.array(series, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        denom = 1.4826 * mad + 1e-6
        return abs(float(x) - med) / denom

    def _clusters_from_pairs(self, pairs: List[Tuple[str, str, float]], top_n: int = 5):
        """Regroupe les paires corrélées en clusters (composantes connexes)."""
        adj = defaultdict(set)
        for a, b, _ in pairs:
            adj[a].add(b)
            adj[b].add(a)
        seen, clusters = set(), []
        for n in adj:
            if n in seen:
                continue
            comp, q = [], [n]
            seen.add(n)
            while q:
                u = q.pop()
                comp.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            clusters.append(sorted(comp))
        clusters.sort(key=lambda c: -len(c))
        return clusters[:top_n]

    def _score_vector_for_explain(self, vec: Dict[str, float]) -> Tuple[float, float]:
        """Retourne (score_model_moyen, proxy_ensemble)."""
        scores = []
        try:
            vec_h = self._hash_project(vec)
            scores.append(self.anomaly_detectors['halfspace_trees'].score_one(vec_h))
        except Exception:
            pass
        try:
            vec_h = self._hash_project(vec)
            scores.append(self.anomaly_detectors['isolation_like'].score_one(vec_h))
        except Exception:
            pass
        if not scores:
            return 0.0, 0.0
        model_score = float(np.mean(scores))
        ensemble_proxy = model_score  # proxy simple
        return model_score, ensemble_proxy

    def _calib(self, name: str, raw: float) -> float:
        st = self.calib_stats[name]
        st['p10'].update(raw)
        st['p90'].update(raw)
        lo = float(st['p10'].get() or 0.0)
        hi = float(st['p90'].get() or 1.0)
        
        # Si pas assez de données, retourner le score brut normalisé
        if hi <= lo + 1e-6:
            return float(np.clip(raw, 0.0, 1.0))
        
        # Calibration adaptative : normaliser entre p10 et p90
        calibrated = (raw - lo) / (hi - lo)
        
        # Permettre aux valeurs extrêmes de dépasser [0,1] puis les borner
        # Cela préserve la sensibilité aux vraies anomalies
        calibrated = np.clip(calibrated, -0.5, 2.0)  # Plus large avant clipping final
        return float(np.clip(calibrated, 0.0, 1.0))

    def _binary_search_counterfactual(
        self,
        metric: str,
        current: float,
        target: float,
        mean_val: float,
        base_vec: Dict[str, float]
    ) -> Tuple[float, float]:
        """Cherche une valeur pour passer sous la cible de score (model/ensemble)."""
        if not np.isfinite(current) or not np.isfinite(mean_val):
            m, e = self._score_vector_for_explain(base_vec)
            return current, (m if self.explain_expected == 'model' else e)

        lo, hi = (mean_val, current) if mean_val < current else (current, mean_val)
        if abs(hi - lo) < 1e-6:
            pad = 0.01 * (abs(mean_val) + 1.0)
            lo -= pad
            hi += pad

        best_val = current
        m, e = self._score_vector_for_explain(base_vec)
        best_score = m if self.explain_expected == 'model' else e

        for _ in range(max(1, self.cf_steps)):
            mid = 0.5 * (lo + hi)
            tmp = dict(base_vec); tmp[metric] = float(mid)
            m2, e2 = self._score_vector_for_explain(tmp)
            sc = m2 if self.explain_expected == 'model' else e2
            if sc <= target:
                best_val, best_score = mid, sc
                hi = mid
            else:
                lo = mid
        return best_val, best_score

    def _safe_scoring(self, anomaly_scores: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in anomaly_scores.items():
            if isinstance(v, dict):
                out[k] = {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float, np.floating))}
            elif isinstance(v, (int, float, np.floating)):
                out[k] = float(v)
            else:
                out[k] = v
        return out

    # ------------------------ Intégration Enrichie ------------------------
    def load_enhanced_decision_file(self, filepath: Optional[str] = None) -> Dict[str, Any]:
        """
        Charge et exploite le fichier de décision enrichi du collecteur Prometheus
        """
        file_path = filepath or self.enhanced_file_path
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                enhanced_data = json.load(f)
            
            # Validation du schéma
            if enhanced_data.get("schema_version", "").startswith("2.0"):
                logger.debug(f"✅ Fichier de décision enrichi chargé: {file_path}")
                return enhanced_data
            else:
                logger.warning(f"⚠️ Schéma de fichier non reconnu: {enhanced_data.get('schema_version')}")
                return {}
                
        except FileNotFoundError:
            logger.debug(f"📁 Fichier de décision enrichi non trouvé: {file_path}")
            return {}
        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement du fichier enrichi: {e}")
            return {}

    def integrate_enhanced_metrics(self, enhanced_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Intègre les données enrichies du collecteur dans l'analyse AIOps
        """
        if not enhanced_data:
            return {}
        
        # Extraire les informations principales
        raw_metrics = enhanced_data.get("raw_metrics", {})
        system_health = enhanced_data.get("system_health", {})
        metrics_analysis = enhanced_data.get("metrics_analysis", {})
        top_anomalies = enhanced_data.get("top_anomalies", [])
        baselines = enhanced_data.get("baselines", {})
        thresholds = enhanced_data.get("thresholds", {})
        
        # Créer le contexte enrichi pour l'AIOps
        enhanced_context = {
            "prometheus_health": {
                "overall_status": system_health.get("overall_status", "unknown"),
                "critical_count": len(system_health.get("critical_metrics", [])),
                "warning_count": len(system_health.get("warning_metrics", [])),
                "healthy_count": len(system_health.get("healthy_metrics", []))
            },
            
            "baseline_deviations": {},
            "trend_analysis": {},
            "threshold_violations": [],
            "metric_priorities": {},
            
            # Scores d'anomalie du collecteur (complètent ceux de l'AIOps)
            "collector_anomaly_scores": {
                anomaly["metric"]: anomaly["score"] 
                for anomaly in top_anomalies
            }
        }
        
        # Analyser les déviations par rapport aux baselines
        for metric, baseline_info in baselines.items():
            deviation_pct = baseline_info.get("deviation_pct", 0)
            enhanced_context["baseline_deviations"][metric] = {
                "deviation_percent": deviation_pct,
                "severity": "high" if deviation_pct > 30 else "medium" if deviation_pct > 15 else "low"
            }
        
        # Analyser les tendances
        for metric, analysis in metrics_analysis.items():
            trends = analysis.get("trends", {})
            if trends:
                enhanced_context["trend_analysis"][metric] = {
                    "direction": trends.get("trend", "unknown"),
                    "1h_change": trends.get("changes", {}).get("1h", 0),
                    "24h_change": trends.get("changes", {}).get("24h", 0),
                    "severity": "high" if abs(trends.get("changes", {}).get("1h", 0)) > 20 else "low"
                }
        
        # Violations de seuils
        for metric, analysis in metrics_analysis.items():
            threshold_status = analysis.get("threshold_status", "healthy")
            if threshold_status in ["warning", "critical"]:
                enhanced_context["threshold_violations"].append({
                    "metric": metric,
                    "status": threshold_status,
                    "current_value": analysis.get("current_value"),
                    "thresholds": analysis.get("thresholds", {})
                })
        
        # Calcul des priorités métriques (combinaison anomalie + seuil + tendance)
        for metric in raw_metrics.keys():
            priority_score = 0.0
            
            # Score baseline (0-0.4)
            if metric in enhanced_context["baseline_deviations"]:
                dev = enhanced_context["baseline_deviations"][metric]
                if dev["severity"] == "high":
                    priority_score += 0.4
                elif dev["severity"] == "medium":
                    priority_score += 0.2
            
            # Score seuil (0-0.3)
            metric_analysis = metrics_analysis.get(metric, {})
            threshold_status = metric_analysis.get("threshold_status", "healthy")
            if threshold_status == "critical":
                priority_score += 0.3
            elif threshold_status == "warning":
                priority_score += 0.15
            
            # Score tendance (0-0.2)
            if metric in enhanced_context["trend_analysis"]:
                trend = enhanced_context["trend_analysis"][metric]
                if trend["severity"] == "high":
                    priority_score += 0.2
            
            # Score anomalie collecteur (0-0.1)
            if metric in enhanced_context["collector_anomaly_scores"]:
                collector_score = enhanced_context["collector_anomaly_scores"][metric]
                priority_score += min(0.1, collector_score * 0.1)
            
            enhanced_context["metric_priorities"][metric] = round(priority_score, 3)
        
        logger.debug(f"🔍 Contexte enrichi intégré: {len(enhanced_context['metric_priorities'])} métriques analysées")
        return enhanced_context

    def generate_enhanced_recommendations(self, enhanced_context: Dict[str, Any]) -> List[str]:
        """
        Génère des recommandations enrichies basées sur l'analyse combinée
        """
        recommendations = []
        
        # Analyse de la santé globale
        health = enhanced_context.get("prometheus_health", {})
        overall_status = health.get("overall_status", "unknown")
        
        if overall_status == "critical":
            recommendations.append("🆘 URGENCE: Système en état critique - Intervention immédiate requise")
        elif overall_status == "warning":
            recommendations.append("⚠️ ATTENTION: Système sous surveillance renforcée")
        
        # Top 3 métriques prioritaires
        priorities = enhanced_context.get("metric_priorities", {})
        top_metrics = sorted(priorities.items(), key=lambda x: x[1], reverse=True)[:3]
        
        for metric, score in top_metrics:
            if score > 0.5:
                # Recommandations spécifiques par type de métrique
                if "cpu" in metric.lower():
                    recommendations.append(f"🔥 CPU: Optimiser les processus gourmands ({metric}: priorité {score:.2f})")
                elif "memory" in metric.lower() or "swap" in metric.lower():
                    recommendations.append(f"💾 MÉMOIRE: Vérifier les fuites et optimiser l'allocation ({metric}: priorité {score:.2f})")
                elif "disk" in metric.lower():
                    recommendations.append(f"💽 DISQUE: Optimiser les I/O ou libérer l'espace ({metric}: priorité {score:.2f})")
                elif "network" in metric.lower():
                    recommendations.append(f"🌐 RÉSEAU: Analyser le trafic et les erreurs ({metric}: priorité {score:.2f})")
                else:
                    recommendations.append(f"⚙️ SYSTÈME: Investiguer {metric} (priorité {score:.2f})")
        
        # Recommandations basées sur les tendances
        trends = enhanced_context.get("trend_analysis", {})
        for metric, trend_info in trends.items():
            if trend_info["severity"] == "high":
                direction = trend_info["direction"]
                change_1h = trend_info["1h_change"]
                if direction == "increasing" and change_1h > 20:
                    recommendations.append(f"📈 TENDANCE: {metric} en forte hausse (+{change_1h:.1f}% en 1h)")
                elif direction == "decreasing" and change_1h < -20:
                    recommendations.append(f"📉 TENDANCE: {metric} en forte baisse ({change_1h:.1f}% en 1h)")
        
        # Recommandations préventives
        violations = enhanced_context.get("threshold_violations", [])
        critical_violations = [v for v in violations if v["status"] == "critical"]
        warning_violations = [v for v in violations if v["status"] == "warning"]
        
        if len(critical_violations) > 2:
            recommendations.append(f"🚨 MULTIPLE: {len(critical_violations)} métriques critiques simultanées")
        elif len(warning_violations) > 5:
            recommendations.append(f"⚠️ PRÉVENTIF: {len(warning_violations)} métriques en alerte - Surveillance accrue")
        
        return recommendations[:8]  # Limiter à 8 recommandations

    def setup_enhanced_monitoring(self):
        """
        Configure le monitoring enrichi avec intégration Prometheus
        """
        # Vérifier la disponibilité du fichier enrichi
        if os.path.exists(self.enhanced_file_path):
            logger.info(f"✅ Fichier de décision enrichi détecté: {self.enhanced_file_path}")
            logger.info("🔗 Intégration Prometheus ↔ AIOps activée")
            
            # Charger une première fois pour validation
            enhanced_data = self.load_enhanced_decision_file()
            if enhanced_data:
                metrics_count = len(enhanced_data.get("raw_metrics", {}))
                logger.info(f"📊 {metrics_count} métriques Prometheus disponibles pour l'AIOps")
                return True
        else:
            logger.warning(f"⚠️ Fichier enrichi non trouvé: {self.enhanced_file_path}")
            logger.warning("💡 Lancez d'abord le collecteur Prometheus pour générer les données enrichies")
            return False

    # ------------------------ Dashboard et persistance ------------------------
    def _build_dashboard_payload(
        self,
        *,
        flat: Dict[str, float],
        latest: Dict[str, Any],
        decision: Any,
        anomaly_scores: Dict[str, Any]
    ) -> Dict[str, Any]:
        ts = latest.get('timestamp') or datetime.now().isoformat(timespec='seconds')
        status = latest.get('status') or getattr(decision, 'status', 'UNKNOWN')
        score = float(latest.get('score', anomaly_scores.get('ensemble_score', 0.0)))
        drift = bool(latest.get('drift', anomaly_scores.get('drift_detected', 0.0) >= 0.5))
        ensemble_weights = anomaly_scores.get('ensemble_weights', {}) or {}
        recos = latest.get('recommended_actions') or getattr(decision, 'recommended_actions', []) or []

        top_infl = latest.get('top_influencers') or []
        counterfactuals = latest.get('counterfactuals') or []
        anomaly_metrics = latest.get('anomaly_metrics') or []
        correlations = latest.get('correlations') or []
        metric_drifts = latest.get('metric_drifts') or []

        ml_hist = list(self.ml_conf_hist)
        if self.dashboard_timeseries_len > 0:
            ml_hist = ml_hist[-self.dashboard_timeseries_len:]
        ml_hist = [float(x) for x in ml_hist if isinstance(x, (int, float, np.floating))]

        anomalies_hist = list(self.anomalies_history)
        if len(anomalies_hist) > 200:
            anomalies_hist = anomalies_hist[-200:]

        raw_items = sorted(flat.items(), key=lambda kv: kv[0])[: self.dashboard_max_raw]
        raw_export = [{"name": k, "value": float(v)} for k, v in raw_items if isinstance(v, (int, float, np.floating))]

        meta = getattr(decision, 'metadata', {}) or {}
        ml_hist_stats = meta.get('ml_hist_stats', {"p5": None, "p50": None, "p95": None, "n": 0})

        return {
            "schema_version": "1.0",
            "timestamp": ts,
            "obs": int(self.observation_count),
            "status": status,
            "score": score,
            "drift": drift,
            "weights": {k: float(v) for k, v in (ensemble_weights or {}).items() if isinstance(v, (int, float, np.floating))},
            "ensemble_weights": {k: float(v) for k, v in (ensemble_weights or {}).items() if isinstance(v, (int, float, np.floating))},
            "scoring_breakdown": self._safe_scoring(anomaly_scores),
            "top_influencers": top_infl,
            "counterfactuals": counterfactuals,
            "anomaly_metrics": anomaly_metrics,
            "correlations": correlations,
            "metric_drifts": metric_drifts,
            "recommended_actions": recos,
            "timeseries": {"ensemble_score": ml_hist, "length": len(ml_hist), "stats": ml_hist_stats},
            "history": {"anomalies_last": anomalies_hist},
            "raw_metrics": {"count": len(flat), "exported": len(raw_export), "items": raw_export}
        }

    def _persist_latest_decision(self) -> None:
        latest = getattr(self, 'latest_decision', None)
        if not latest:
            return
        try:
            if self.latest_json_path:
                p = Path(self.latest_json_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(p.suffix + '.tmp')
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(latest, f, ensure_ascii=False, indent=2)
                os.replace(tmp, p)
                logger.debug(f"Wrote latest_decision snapshot → {p.resolve()}")
            if self.latest_ndjson_path:
                p2 = Path(self.latest_ndjson_path)
                p2.parent.mkdir(parents=True, exist_ok=True)
                record = dict(latest); record['obs'] = int(self.observation_count)
                with open(p2, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
        except Exception as e:
            logger.warning(f"Persist latest_decision JSON failed: {e}")

    def _persist_dashboard_json(self, payload: Dict[str, Any]) -> None:
        if not self.dashboard_json_path:
            return
        try:
            p = Path(self.dashboard_json_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + '.tmp')
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
            logger.debug(f"Wrote dashboard snapshot → {p.resolve()}")
        except Exception as e:
            logger.warning(f"Persist dashboard JSON failed: {e}")

    def _ensure_json_files_exist(self) -> None:
        ts = datetime.now().isoformat(timespec='seconds')
        dash = {
            "schema_version": "1.0",
            "timestamp": ts, "obs": int(self.observation_count),
            "status": "INIT", "score": 0.0, "drift": False,
            "weights": {}, "ensemble_weights": {}, "scoring_breakdown": {},
            "top_influencers": [], "counterfactuals": [],
            "anomaly_metrics": [], "correlations": [],
            "metric_drifts": [], "recommended_actions": [],
            "timeseries": {"ensemble_score": [], "length": 0, "stats": {"p5": None, "p50": None, "p95": None, "n": 0}},
            "history": {"anomalies_last": []},
            "raw_metrics": {"count": 0, "exported": 0, "items": []}
        }
        try:
            self._persist_dashboard_json(dash)
        except Exception as e:
            logger.warning(f"Init dashboard JSON creation failed: {e}")
        try:
            self.latest_decision = {
                "timestamp": ts, "status": "INIT", "score": 0.0,
                "weights": {}, "ensemble_weights": {},
                "top_influencers": [], "counterfactuals": [],
                "recommended_actions": [], "drift": False,
                "metric_drifts": [], "correlations": [], "anomaly_metrics": [],
                "raw_metrics": {}  # <<< placeholder
            }
            self._persist_latest_decision()
        except Exception as e:
            logger.warning(f"Init latest_decision JSON creation failed: {e}")

    def _build_latest_decision(
        self,
        status: str,
        anomaly_scores: Dict[str, float],
        influences: List[Tuple[str, float]],
        correlations: List[Tuple[str, str, float]],
        anomalies_ml: Dict[str, float],
        recommended_actions: List[str],
        flat_current: Dict[str, float]
    ) -> Dict[str, Any]:
        ts = datetime.now().isoformat(timespec='seconds')
        score = float(anomaly_scores.get('ensemble_score', 0.0))
        ensemble_weights = anomaly_scores.get('ensemble_weights', {})
        drift_flag = bool(anomaly_scores.get('drift_detected', 0.0) >= 0.5)

        # Top-k influenceurs
        topk = list(influences)[:self.explain_topk]
        top_infl = [{'metric': k.replace('prom.', ''), 'contribution': float(v)} for k, v in topk]

        # Clusters corrélés
        clusters = self._clusters_from_pairs(correlations, top_n=self.explain_topk)
        corr_out = [{'size': len(cl), 'members': [m.replace('prom.', '') for m in cl]} for cl in clusters]

        # Moyennes historiques (pour CF)
        hist = list(self.recent_history)
        hist_means = {}
        for k in flat_current.keys():
            if not k.startswith('prom.'):
                continue
            vals = [h.get(k) for h in hist if k in h and np.isfinite(h.get(k))]
            if vals:
                hist_means[k] = float(np.mean(vals))

        base_vec = {k: flat_current[k] for k in flat_current.keys() if k.startswith('prom.')}
        _ = self._score_vector_for_explain(base_vec)  # warm
        target = float(os.getenv('CF_TARGET', self.cf_target))

        # Contre-factuels
        cf_list = []
        for k, _ in topk:
            mean_val = hist_means.get(k); cur_val = flat_current.get(k)
            if mean_val is None or cur_val is None:
                continue
            suggested, sc = self._binary_search_counterfactual(k, float(cur_val), target, float(mean_val), base_vec)
            delta = float(suggested - float(cur_val))
            cf_list.append({
                'metric': k.replace('prom.', ''),
                'current': float(cur_val),
                'suggested': float(suggested),
                'delta': float(delta),
                'expected_score': float(sc),
                'target_type': self.explain_expected
            })
            if len(cf_list) >= self.explain_topk:
                break

        # Anomaly metrics
        anoms = [{'metric': k.replace('prom.', ''), 'value': float(v)}
                 for k, v in anomalies_ml.items() if np.isfinite(v)]

        payload: Dict[str, Any] = {}
        payload['ensemble_weights'] = ensemble_weights

        # Champs "classiques" contrôlés par LATEST_DECISION_FIELDS
        for field in self.latest_decision_fields:
            if field == 'timestamp':
                payload['timestamp'] = ts
            elif field == 'status':
                payload['status'] = status
            elif field == 'score':
                payload['score'] = score
            elif field == 'weights':
                payload['weights'] = ensemble_weights  # alias
            elif field == 'drift':
                payload['drift'] = drift_flag
            elif field == 'metric_drifts':
                payload['metric_drifts'] = self.last_metric_drifts[:self.explain_topk]
            elif field == 'top_influencers':
                payload['top_influencers'] = top_infl
            elif field == 'counterfactuals':
                payload['counterfactuals'] = cf_list
            elif field == 'correlations':
                payload['correlations'] = corr_out
            elif field == 'anomaly_metrics':
                payload['anomaly_metrics'] = anoms
            elif field == 'recommended_actions':
                payload['recommended_actions'] = recommended_actions
            elif field == 'scoring_breakdown' and self.latest_decision_style == 'verbose':
                payload['scoring_breakdown'] = self._safe_scoring(anomaly_scores)

        # >>> NOUVEAU : inclure TOUJOURS les métriques brutes (41 par défaut)
        if self.latest_include_raw:
            keys = [k for k in flat_current.keys() if k.startswith('prom.') and is_finite(flat_current.get(k))]
            keys.sort()
            if self.latest_raw_metrics_count > 0:
                keys = keys[:self.latest_raw_metrics_count]
            raw_map = {k.replace('prom.', ''): float(flat_current[k]) for k in keys}
            payload['raw_metrics'] = raw_map

        return payload

    def get_latest_decision(self) -> Dict[str, Any]:
        return dict(self.latest_decision)

    # ------------------------ Warm start ------------------------
    def _warm_start(self, days: int, step: str = "5m") -> None:
        if not self.prometheus_collector:
            logger.info("Warm-start skipped: no Prometheus collector")
            return

        hours = max(1, int(days) * 24)
        logger.info(f"Warm-start: fetching ~{hours}h history at step {step}…")

        try:
            df = self.prometheus_collector.get_historical_metrics(hours=hours, step=step)
        except Exception as e:
            logger.warning(f"Warm-start history fetch failed: {e}")
            return

        if df is None or getattr(df, 'empty', True):
            logger.info("Warm-start: no historical data returned")
            return

        try:
            df = df.sort_index()
        except Exception:
            pass

        total = len(df)
        processed = 0
        report_every = max(500, total // 20)

        for idx, row in df.iterrows():
            try:
                x = {}
                for col, val in row.items():
                    try:
                        fval = float(val)
                    except Exception:
                        fval = np.nan
                    key = f"prom.{col}"
                    if self.feature_allowlist and key not in self.feature_allowlist:
                        continue
                    if self.feature_denylist and key in self.feature_denylist:
                        continue
                    if np.isfinite(fval):
                        x[key] = fval
            except Exception:
                continue

            # Update stats
            for name, val in x.items():
                s = self.metric_stats[name]
                for stat_name in ['mean', 'var', 'min', 'max', 'q95', 'q90', 'q99']:
                    s[stat_name].update(val)

            # Baselines EMA avec le timestamp réel de la ligne historique
            try:
                ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
                hr = ts.hour
                wd = ts.weekday()
                dtp = self._daytype(ts)
                for k, v in x.items():
                    self.baseline_by_hour[k][hr].update(float(v))
                    self.baseline_by_wd_hour[k][wd][hr].update(float(v))
                    self.baseline_by_daytype[k][dtp][hr].update(float(v))
            except Exception:
                pass

            # Train anomaly detectors
            try:
                x_proj = self._hash_project(x)
                if 'halfspace_trees' in self.anomaly_detectors:
                    self.anomaly_detectors['halfspace_trees'].learn_one(x_proj)
                if 'isolation_like' in self.anomaly_detectors:
                    self.anomaly_detectors['isolation_like'].learn_one(x_proj)
            except Exception:
                pass

            self.recent_history.append(x)
            processed += 1

            if processed % report_every == 0:
                logger.info(f"Warm-start progress: {processed}/{total} ({processed*100//max(1,total)}%)")

        logger.info(f"Warm-start completed: {processed} points replayed")

    # ------------------------ Init détecteurs ------------------------
    def _initialize_anomaly_detectors(self) -> Dict[str, Any]:
        detectors = {
            'halfspace_trees': anomaly.HalfSpaceTrees(
                n_trees=25, height=12, window_size=250, seed=42  # Paramètres plus sensibles
            ),
            'isolation_like': compose.Pipeline(
                preprocessing.StandardScaler(),
                anomaly.HalfSpaceTrees(n_trees=20, height=10, window_size=200)  # Paramètres plus sensibles
            ),
            'drift_detector': drift.ADWIN(delta=self._adwin_delta),
            'metrics': {
                'precision': metrics.Precision(),
                'recall': metrics.Recall(),
                'f1': metrics.F1(),
                'accuracy': metrics.Accuracy(),
            },
        }
        logger.info("ML detectors initialized with enhanced sensitivity")
        return detectors

    # ------------------------ Boucle principale ------------------------
    async def start_monitoring(self):
        self.is_running = True
        try:
            self._ensure_json_files_exist()
        except Exception as e:
            logger.warning(f"Ensure JSON at start failed: {e}")

        try:
            while self.is_running:
                metrics_sample = await self._collect_metrics()
                
                # Utiliser l'analyse enrichie si disponible
                if self.use_enhanced_integration:
                    result = await self._analyze_metrics_enhanced(metrics_sample)
                else:
                    result = await self._analyze_metrics(metrics_sample)

                try:
                    self._persist_latest_decision()
                    dash = self._build_dashboard_payload(
                        flat=result['raw_metrics'],
                        latest=result['latest_decision'],
                        decision=result['ml_decision'],
                        anomaly_scores=result['anomaly_scores']
                    )
                    self._persist_dashboard_json(dash)
                except Exception as e:
                    logger.warning(f"JSON persist failed: {e}")

                # Utiliser le logging enrichi si disponible
                if self.use_enhanced_integration and 'enhanced_context' in result:
                    self._log_enhanced_results(result)
                else:
                    self._log_results(result)

                if time.time() - self.last_save_time >= self.autosave_interval:
                    self.save_model_state()

                await asyncio.sleep(self.monitoring_interval)
        finally:
            self.is_running = False

    # ------------------------ Collecte ------------------------
    async def _collect_metrics(self) -> Dict[str, float]:
        if not self.prometheus_collector:
            raise RuntimeError("Prometheus collector not initialized")

        last_err: Optional[Exception] = None
        for _ in range(3):
            try:
                raw = await asyncio.to_thread(self.prometheus_collector.get_current_metrics)

                def _safe(v: Any) -> float:
                    try:
                        f = float(v)
                        return f if np.isfinite(f) else np.nan
                    except Exception:
                        return np.nan

                flat = {}
                for k, v in raw.items():
                    key = f"prom.{k}"
                    if self.feature_allowlist and key not in self.feature_allowlist:
                        continue
                    if self.feature_denylist and key in self.feature_denylist:
                        continue
                    val = _safe(v)
                    if np.isfinite(val):
                        flat[key] = val

                logger.info(f"Collecté {len(flat)} métriques depuis Prometheus")
                return flat
            except Exception as e:
                last_err = e
                await asyncio.sleep(0.2)

        raise RuntimeError(f"Prometheus collection failed after retries: {last_err}")

    # ------------------------ Analyse enrichie ------------------------
    async def _analyze_metrics_enhanced(self, flat: Dict[str, float]) -> Dict[str, Any]:
        """
        Version enrichie de l'analyse des métriques qui intègre les données du collecteur
        """
        # Analyse ML classique (existante)
        classic_result = await self._analyze_metrics(flat)
        
        # Charger et intégrer les données enrichies
        enhanced_data = self.load_enhanced_decision_file()
        enhanced_context = self.integrate_enhanced_metrics(enhanced_data)
        
        # Recommandations enrichies
        enhanced_recommendations = self.generate_enhanced_recommendations(enhanced_context)
        
        # Fusionner les résultats
        enhanced_result = dict(classic_result)
        enhanced_result["enhanced_context"] = enhanced_context
        enhanced_result["collector_health"] = enhanced_data.get("system_health", {})
        enhanced_result["enhanced_recommendations"] = enhanced_recommendations
        enhanced_result["metric_priorities"] = enhanced_context.get("metric_priorities", {})
        enhanced_result["baseline_deviations"] = enhanced_context.get("baseline_deviations", {})
        enhanced_result["trend_analysis"] = enhanced_context.get("trend_analysis", {})
        
        # Mettre à jour latest_decision avec les informations enrichies
        if hasattr(self, 'latest_decision'):
            self.latest_decision.update({
                "enhanced_context": enhanced_context,
                "enhanced_recommendations": enhanced_recommendations,
                "collector_integration": {
                    "status": "active",
                    "last_update": enhanced_data.get("timestamp", "unknown"),
                    "metrics_analyzed": len(enhanced_context.get("metric_priorities", {}))
                }
            })
        
        return enhanced_result

    # ------------------------ Analyse ------------------------
    async def _analyze_metrics(self, flat: Dict[str, float]) -> Dict[str, Any]:
        self.recent_history.append(flat.copy())

        # Stats
        for name, val in flat.items():
            if not np.isfinite(val):
                continue
            s = self.metric_stats[name]
            for stat_name in ['mean', 'var', 'min', 'max', 'q95', 'q90', 'q99']:
                s[stat_name].update(val)

        anomaly_scores: Dict[str, float] = {}

        # Hampel
        hampel_flags = []
        for k, v in flat.items():
            hist = self.hampel_hist[k]
            hist.append(float(v))
            z = self._hampel_z(list(hist), float(v))
            if z >= self.hampel_k:
                hampel_flags.append((k, z))
        anomaly_scores['hampel'] = float(np.mean([min(1.0, z / (self.hampel_k * 2.0)) for _, z in hampel_flags])) if hampel_flags else 0.0

        # Features
        x = flat.copy()
        now_dt = datetime.now()
        x['ctx.is_weekend'] = 1.0 if now_dt.weekday() >= 5 else 0.0
        x['ctx.is_holiday'] = 1.0 if now_dt.date().isoformat() in self.holidays else 0.0

        # Baselines
        try:
            now = now_dt
            wd = now.weekday()
            hr = now.hour
            dtp = self._daytype(now)

            def _apply_baseline(bval, key):
                if np.isfinite(bval):
                    x[key] = float(x.get(key, 0.0) - bval)

            for k, v in list(flat.items()):
                applied = False
                if self.use_daytype_baseline:
                    b = self.baseline_by_daytype[k][dtp][hr].get()
                    if np.isfinite(b):
                        _apply_baseline(b, k); applied = True
                if not applied and self.use_weekly_baseline:
                    b = self.baseline_by_wd_hour[k][wd][hr].get()
                    if np.isfinite(b):
                        _apply_baseline(b, k); applied = True
                if not applied and self.use_seasonal_baseline:
                    b = self.baseline_by_hour[k][hr].get()
                    if np.isfinite(b):
                        _apply_baseline(b, k)
        except Exception:
            pass

        # Trend
        if self.use_trend_features:
            try:
                for k, v in list(flat.items()):
                    stt = self.metric_ewma.get(k)
                    if not stt:
                        stt = {'ewma_s': float(v), 'ewma_l': float(v), 'var': 0.0}
                    ewma_s_prev = stt['ewma_s']
                    ewma_l_prev = stt['ewma_l']
                    stt['ewma_s'] = self.ewma_alpha_short * float(v) + (1 - self.ewma_alpha_short) * ewma_s_prev
                    stt['ewma_l'] = self.ewma_alpha_long * float(v) + (1 - self.ewma_alpha_long) * ewma_l_prev
                    momentum = stt['ewma_s'] - stt['ewma_l']
                    delta = float(v) - ewma_s_prev
                    stt['var'] = 0.9 * stt['var'] + 0.1 * (delta * delta)
                    vol = float(np.sqrt(max(stt['var'], 0.0)))
                    x[f"{k}__mom"] = float(momentum)
                    x[f"{k}__vol"] = float(vol)
                    self.metric_ewma[k] = stt
            except Exception:
                pass

        # Lags & robust
        if self.use_lag_features:
            try:
                for k, v in flat.items():
                    self.metric_history[k].append(float(v))

                for k in list(flat.keys()):
                    hist = self.metric_history.get(k)
                    if not hist:
                        continue
                    arr = list(hist)
                    for L in self.lag_offsets:
                        if len(arr) > L:
                            prev = float(arr[-1 - L]); cur = float(arr[-1])
                            x[f"{k}__lag{L}_delta"] = float(cur - prev)
                            if abs(prev) > 1e-6:
                                x[f"{k}__lag{L}_ratio"] = float(cur / prev)

                robust_scores = []
                w = self.robust_window
                for k, hist in self.metric_history.items():
                    if len(hist) >= max(10, min(50, w // 4)):
                        data = np.array(hist[-w:], dtype=float)
                        med = float(np.median(data))
                        mad = float(np.median(np.abs(data - med)))
                        denom = 1.4826 * mad if mad > 1e-12 else (np.std(data) + 1e-6)
                        z = abs((float(hist[-1]) - med) / (denom + 1e-6))
                        robust_scores.append(min(1.0, z / 6.0))
                anomaly_scores['robust'] = float(np.mean(robust_scores)) if robust_scores else 0.0
            except Exception:
                pass
        else:
            anomaly_scores['robust'] = 0.0

        # Projection
        x_vec = self._hash_project(x)

        # HST (calibré avec boost initial)
        try:
            raw_hs = self.anomaly_detectors['halfspace_trees'].score_one(x_vec)
            # Boost initial si peu de données d'entraînement
            if self.observation_count < 100:
                raw_hs = min(1.0, raw_hs * 1.5)  # Amplifier pendant l'apprentissage
            hs_score = self._calib('halfspace_trees', raw_hs)
            anomaly_scores['halfspace_trees'] = float(hs_score)
            self.anomaly_detectors['halfspace_trees'].learn_one(x_vec)
        except Exception as e:
            logger.warning(f"HalfSpaceTrees error: {e}")
            anomaly_scores['halfspace_trees'] = 0.0

        # Isolation-like (calibré avec boost initial)
        try:
            raw_iso = self.anomaly_detectors['isolation_like'].score_one(x_vec)
            # Boost initial si peu de données d'entraînement
            if self.observation_count < 100:
                raw_iso = min(1.0, raw_iso * 1.5)  # Amplifier pendant l'apprentissage
            iso_score = self._calib('isolation_like', raw_iso)
            anomaly_scores['isolation_like'] = float(iso_score)
            self.anomaly_detectors['isolation_like'].learn_one(x_vec)
        except Exception as e:
            logger.warning(f"Isolation-like error: {e}")
            anomaly_scores['isolation_like'] = 0.0

        # Statistical (z-score avec normalisation améliorée)
        try:
            values = list(x_vec.values())
            if values:
                # Utiliser les statistiques globales pour plus de stabilité
                all_vals = []
                for metric_stats in self.metric_stats.values():
                    if hasattr(metric_stats['mean'], 'get'):
                        mean_val = metric_stats['mean'].get()
                        if mean_val is not None and np.isfinite(mean_val):
                            all_vals.append(abs(mean_val))
                
                if all_vals:
                    global_mean = float(np.mean(all_vals))
                    global_std = float(np.std(all_vals)) if len(all_vals) > 1 else 1.0
                    
                    # Score basé sur l'écart à la distribution globale
                    current_mean = float(np.mean([abs(v) for v in values]))
                    z_score = abs(current_mean - global_mean) / (global_std + 1e-6)
                    stat_score = float(1.0 - np.exp(-z_score / 2.0))  # Plus sensible aux écarts
                else:
                    # Fallback : utiliser la variance des valeurs actuelles
                    mu = float(np.mean(values))
                    sd = float(np.std(values)) if len(values) > 1 else 1.0
                    z = abs(mu) / (sd + 1e-6)
                    stat_score = float(np.tanh(z / 2.0))  # Diviseur réduit pour plus de sensibilité
                
                anomaly_scores['statistical'] = stat_score
            else:
                anomaly_scores['statistical'] = 0.0
        except Exception as e:
            logger.warning(f"Statistical error: {e}")
            anomaly_scores['statistical'] = 0.0

        # Ensemble avec pondération adaptative et debug intensif
        lam = self.ensemble_lambda
        detector_scores_debug = {}
        
        for d in self.detector_list:
            s = float(anomaly_scores.get(d, 0.0))
            detector_scores_debug[d] = s
            st = self.detector_stats[d]
            st['ema'] = self._ema_update(st['ema'], s, lam)
            st['ema2'] = self._ema_update(st['ema2'], s * s, lam)
            st['high_rate'] = self._ema_update(st['high_rate'], 1.0 if s >= self.ensemble_high_thr else 0.0, lam)

        eps = 1e-6
        weights = {}
        
        # Phase d'initialisation : poids égaux
        if self.observation_count < 50:
            for d in self.detector_list:
                weights[d] = 1.0 / len(self.detector_list)
        else:
            # Phase normale : pondération basée sur performance
            for d in self.detector_list:
                st = self.detector_stats[d]
                var = max(st['ema2'] - st['ema'] ** 2, 0.0)
                
                # Favoriser les détecteurs avec variance modérée (ni trop stable ni trop erratique)
                stability = 1.0 / (eps + var + 0.1)  # Pénalité réduite pour variance
                
                # Favoriser les détecteurs qui trouvent parfois des anomalies
                sensitivity = st['high_rate'] + 0.1  # Bonus de base pour éviter les poids nuls
                
                # Score moyen du détecteur (favoriser ceux qui scorent modérément)
                avg_score = st['ema'] + 0.05  # Bonus de base
                
                weights[d] = stability * sensitivity * avg_score

        # Safety cap to avoid a single detector dominating the ensemble
        try:
            max_det_w = float(os.getenv('ENSEMBLE_MAX_DET_WEIGHT', '0.6'))
        except Exception:
            max_det_w = 0.6

        # Clamp then renormalize
        for d in list(weights.keys()):
            weights[d] = float(min(max_det_w, max(0.0, weights[d])))
        w_sum = sum(weights.values()) or 1.0
        for d in weights:
            weights[d] /= w_sum

        # Calcul du score d'ensemble avec debugging
        ensemble_score = sum(weights[d] * float(anomaly_scores.get(d, 0.0)) for d in self.detector_list)
        
        # Debug : log des scores individuels
        if self.observation_count % 10 == 0:  # Log tous les 10 cycles
            detector_details = {d: f"{anomaly_scores.get(d, 0.0):.3f}" for d in self.detector_list}
            logger.debug(f"Detector scores: {detector_details}")
            logger.debug(f"Detector weights: {weights}")
        
        # Boost si plusieurs détecteurs sont d'accord
        high_detectors = sum(1 for d in self.detector_list if anomaly_scores.get(d, 0.0) > 0.3)
        consensus_boost = 0.0
        if high_detectors >= 2:
            consensus_boost = min(0.3, high_detectors * 0.1)
            ensemble_score = min(1.0, ensemble_score + consensus_boost)
            logger.debug(f"Consensus boost applied: +{consensus_boost:.3f} (detectors: {high_detectors})")
        
        # Dampening during cold-start or when too few metrics available
        try:
            metrics_count_conf = sum(1 for v in flat.values() if np.isfinite(v))
        except Exception:
            metrics_count_conf = len(flat)

        if (self.observation_count < self.cold_start_grace_obs) or (metrics_count_conf < self.min_metrics_for_confident):
            damping = 0.3 if metrics_count_conf < self.min_metrics_for_confident else 0.5
            ensemble_score = float(min(1.0, ensemble_score * damping))
            logger.debug(
                f"Cold-start/low-metrics dampening applied → metrics={metrics_count_conf}, "
                f"obs={self.observation_count}, damping={damping}"
            )

        anomaly_scores['ensemble_score'] = float(ensemble_score)
        anomaly_scores['ensemble_weights'] = {k: float(v) for k, v in weights.items()}
        anomaly_scores['consensus_boost'] = float(consensus_boost)  # Pour debugging

        # Drift global
        try:
            avg_score = float(np.mean([v for k, v in anomaly_scores.items() if k in self.detector_list]))
            self._last_avg_score = avg_score
            self.anomaly_detectors['drift_detector'].update(avg_score)
            dd = self.anomaly_detectors['drift_detector']
            drift_detected = bool(getattr(dd, 'change_detected', False) or getattr(dd, 'drift', False))
            anomaly_scores['drift_detected'] = 1.0 if drift_detected else 0.0
        except Exception as e:
            logger.warning(f"Drift detection error: {e}")
            anomaly_scores['drift_detected'] = 0.0

        # Drift par métrique
        self.last_metric_drifts = []
        try:
            from river import drift as _river_drift
            ad_cls = getattr(_river_drift, 'ADWIN', None)
        except Exception:
            ad_cls = None

        if ad_cls is not None:
            if not hasattr(self, 'metric_drift'):
                self.metric_drift = {}
            for k, v in flat.items():
                det = self.metric_drift.get(k)
                if det is None:
                    det = ad_cls(delta=self._adwin_delta)
                    self.metric_drift[k] = det
                det.update(float(v))
                changed = bool(getattr(det, 'change_detected', False) or getattr(det, 'drift', False))
                if changed:
                    self.last_metric_drifts.append(k)
                    self.metric_history.pop(k, None)

        # Update baselines
        try:
            now = datetime.now()
            wd = now.weekday()
            hr = now.hour
            dtp = self._daytype(now)
            allow_update = True
            allow_update &= (anomaly_scores.get('ensemble_score', 0.0) <= self.baseline_update_max_score)
            allow_update &= (anomaly_scores.get('drift_detected', 0.0) < 0.5)
            allow_update &= (anomaly_scores.get('hampel', 0.0) < 0.5)
            if allow_update:
                for k, v in flat.items():
                    if self.use_seasonal_baseline:
                        self.baseline_by_hour[k][hr].update(float(v))
                    if self.use_weekly_baseline:
                        self.baseline_by_wd_hour[k][wd][hr].update(float(v))
                    if self.use_daytype_baseline:
                        self.baseline_by_daytype[k][dtp][hr].update(float(v))
        except Exception:
            pass

        # Influence avec debugging amélioré
        influences: Dict[str, float] = {}
        hist = list(self.recent_history)
        base_keys = [k for k in flat.keys() if k.startswith('prom.')]
        hist_means: Dict[str, float] = {}
        
        # Calcul des moyennes historiques avec plus de robustesse
        for k in base_keys:
            vals = [h.get(k) for h in hist if k in h and is_finite(h.get(k))]
            if len(vals) >= 5:  # Minimum 5 valeurs pour une moyenne fiable
                hist_means[k] = float(np.mean(vals))

        def score_vector(vec: Dict[str, float]) -> float:
            scores = []
            try:
                vec_h = self._hash_project(vec)
                scores.append(self.anomaly_detectors['halfspace_trees'].score_one(vec_h))
            except Exception:
                pass
            try:
                vec_h = self._hash_project(vec)
                scores.append(self.anomaly_detectors['isolation_like'].score_one(vec_h))
            except Exception:
                pass
            return float(np.mean(scores)) if scores else 0.0

        x_base = {'ctx.is_weekend': x.get('ctx.is_weekend', 0.0),
                  'ctx.is_holiday': x.get('ctx.is_holiday', 0.0)}
        for k in base_keys:
            x_base[k] = flat[k]

        base_score = score_vector(self._hash_project(x_base))
        
        # Calcul d'influence plus robuste
        influence_count = 0
        for fname in base_keys[:50]:  # Limiter pour performance
            if fname in hist_means:
                tmp = dict(x_base)
                tmp[fname] = hist_means[fname]
                alt_score = score_vector(self._hash_project(tmp))
                infl = max(0.0, base_score - alt_score)
                
                # Seuil plus strict pour éviter le bruit
                if infl > 0.005:  # Seuil minimal plus élevé
                    influences[fname] = float(infl)
                    influence_count += 1
        
        logger.debug(f"Calculated {influence_count} significant influences (base_score: {base_score:.3f})")

        # Corrélations
        self.last_corr_pairs = []
        try:
            if len(hist) >= 10:
                all_keys = list(x.keys())
                variances: List[Tuple[str, float]] = []
                for k in all_keys:
                    vals = [h.get(k) for h in hist if k in h and is_finite(h.get(k))]
                    if len(vals) >= 10:
                        variances.append((k, float(np.var(vals))))
                variances.sort(key=lambda t: t[1], reverse=True)
                sel = [k for k, _ in variances[:20]]
                if len(sel) >= 2:
                    data = np.array([[h.get(k, np.nan) for h in hist] for k in sel], dtype=float)
                    mask = ~np.isnan(data).any(axis=0)
                    data = data[:, mask]
                    if data.shape[1] >= 10:
                        corr = np.corrcoef(data)
                        pairs: List[Tuple[str, str, float]] = []
                        for i in range(len(sel)):
                            for j in range(i + 1, len(sel)):
                                c = corr[i, j]
                                if np.isfinite(c) and abs(c) >= 0.7:
                                    pairs.append((sel[i], sel[j], float(c)))
                        pairs.sort(key=lambda t: abs(t[2]), reverse=True)
                        self.last_corr_pairs = pairs[:10]
        except Exception:
            pass

        # Top influenceurs avec filtrage des contributions nulles
        top_infl = sorted(influences.items(), key=lambda t: t[1], reverse=True)
        # CORRECTION : Filtrer les influences nulles ou très faibles
        top_infl = [(k, v) for k, v in top_infl if v > 0.001][:10]  # Seuil minimum
        self.last_ml_influencers = [(k, float(v)) for k, v in top_infl]
        anomalies_ml = {k: flat.get(k, np.nan) for k, v in top_infl if v > 0.01}

        # Fallback: si aucune influence significative n'est trouvée, utiliser un classement robuste par z-score
        if not top_infl:
            try:
                z_map: Dict[str, float] = {}
                for k in base_keys:
                    hist_k = self.metric_history.get(k)
                    if not hist_k:
                        continue
                    arr = list(hist_k)
                    if len(arr) >= max(10, min(50, self.robust_window // 4)):
                        data = np.array(arr[-self.robust_window:], dtype=float)
                        med = float(np.median(data))
                        mad = float(np.median(np.abs(data - med)))
                        denom = 1.4826 * mad if mad > 1e-12 else (np.std(data) + 1e-6)
                        z = abs((float(arr[-1]) - med) / (denom + 1e-6))
                        z_map[k] = float(z)

                if z_map:
                    # Garder uniquement les déviations significatives
                    topz = sorted(z_map.items(), key=lambda t: t[1], reverse=True)[:10]
                    top_infl = [(k, float(min(1.0, z / 6.0))) for k, z in topz if z >= 2.0]
                    self.last_ml_influencers = [(k, float(v)) for k, v in top_infl]
                    anomalies_ml = {k: flat.get(k, np.nan) for k, _ in top_infl}
                    logger.debug(f"Fallback influencers from robust z-scores: {[(k.replace('prom.',''), v) for k, v in top_infl[:3]]}")
            except Exception:
                pass
        
        # Debug amélioré: log des vraies anomalies avec leurs scores
        real_anomalies = len([v for v in influences.values() if v > 0.01])
        logger.info(f"ML anomalies detected: {real_anomalies} / {len(flat)} metrics (seuil: 0.01)")
        if real_anomalies > 0:
            top_3 = [(k.replace('prom.', ''), v) for k, v in top_infl[:3]]
            logger.info(f"Top anomalies: {top_3}")

        # Decision
        decision = self._create_ml_decision(flat, anomalies_ml, anomaly_scores)

        # latest_decision
        influences_list = list(self.last_ml_influencers)
        correlations_list = list(self.last_corr_pairs) if self.last_corr_pairs else []
        latest = self._build_latest_decision(
            status=decision.status,
            anomaly_scores=anomaly_scores,
            influences=influences_list,
            correlations=correlations_list,
            anomalies_ml=anomalies_ml,
            recommended_actions=decision.recommended_actions,
            flat_current=flat
        )
        self.latest_decision = latest

        return {
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'obs_count': self.observation_count,
            'metrics_count': len(flat),
            'ml_decision': decision,
            'anomalies': anomalies_ml,
            'anomaly_scores': anomaly_scores,
            'raw_metrics': flat,
            'latest_decision': latest,
        }

    # ------------------------ Décision ------------------------
    def _create_ml_decision(
        self,
        flat: Dict[str, float],
        anomalies: Dict[str, float],
        anomaly_scores: Dict[str, float]
    ) -> MLDecision:
        ml_score = float(anomaly_scores.get('ensemble_score', 0.0))

        try:
            if np.isfinite(ml_score):
                self.ml_conf_hist.append(ml_score)
        except Exception:
            pass

        # CORRECTION : Ajuster les seuils si pas d'anomalies réelles détectées
        real_anomaly_count = len(anomalies)
        if real_anomaly_count == 0 and ml_score > 0.3:
            # Si score élevé mais pas d'anomalies concrètes, ajuster le statut
            if ml_score >= 0.8:
                status = 'MONITORING_REQUIRED'  # Au lieu de ANOMALY_CONFIRMED
                logger.debug(f"Score ajusté: {ml_score:.2f} -> MONITORING (pas d'anomalies concrètes)")
            elif ml_score >= 0.5:
                status = 'MONITORING_REQUIRED'
            else:
                status = 'SYSTEM_HEALTHY'
        else:
            # Logique normale si anomalies détectées
            if ml_score >= self.ml_threshold_high:
                status = 'ANOMALY_CONFIRMED'
            elif ml_score >= self.ml_threshold_medium:
                status = 'ANOMALY_PROBABLE' 
            elif ml_score >= self.ml_threshold_low:
                status = 'MONITORING_REQUIRED'
            else:
                status = 'SYSTEM_HEALTHY'

        drift_detected = bool(anomaly_scores.get('drift_detected', 0.0) >= 0.5)
        reasoning = f"ML ensemble score: {ml_score:.2f} ({real_anomaly_count} anomalies)"
        if drift_detected:
            reasoning += " (drift detected)"

        recommended_actions = []
        if status != 'SYSTEM_HEALTHY' and anomalies:
            cpu_anomaly = any('cpu' in k.lower() for k in anomalies.keys())
            mem_anomaly = any('memory' in k.lower() or 'mem' in k.lower() for k in anomalies.keys())
            disk_anomaly = any('disk' in k.lower() for k in anomalies.keys())
            net_anomaly = any('network' in k.lower() or 'net' in k.lower() for k in anomalies.keys())
            if cpu_anomaly:
                recommended_actions.append('Investigate CPU utilization patterns')
            if mem_anomaly:
                recommended_actions.append('Check memory consumption and potential leaks')
            if disk_anomaly:
                recommended_actions.append('Review disk I/O patterns and space usage')
            if net_anomaly:
                recommended_actions.append('Analyze network traffic patterns')
            if not any([cpu_anomaly, mem_anomaly, disk_anomaly, net_anomaly]):
                recommended_actions.append('Review system metrics and logs for unusual patterns')
        elif status != 'SYSTEM_HEALTHY':
            # Actions génériques si score élevé mais pas d'anomalies spécifiques
            recommended_actions.append('Monitor system for emerging patterns')

        ml_hist_stats = {"p5": None, "p50": None, "p95": None, "n": 0}
        try:
            arr = np.array(list(self.ml_conf_hist), dtype=float)
            if arr.size >= 3:
                ml_hist_stats = {
                    "p5": float(np.percentile(arr, 5)),
                    "p50": float(np.percentile(arr, 50)),
                    "p95": float(np.percentile(arr, 95)),
                    "n": int(arr.size),
                }
        except Exception:
            pass

        _scoring = self._safe_scoring(anomaly_scores)

        metadata = {
            'ml_score': ml_score,
            'anomaly_count': len(anomalies),
            'real_anomaly_count': real_anomaly_count,  # NOUVEAU : compteur réel
            'drift_detected': drift_detected,
            'correlations': self.last_corr_pairs[:5] if self.last_corr_pairs else [],
            'metric_drifts': self.last_metric_drifts[:10],
            'ml_influencers': self.last_ml_influencers[:5],
            'ml_hist_stats': ml_hist_stats,
            'scoring_breakdown': _scoring,
            'baseline_sources': {
                'weekly': self.use_weekly_baseline,
                'hourly': self.use_seasonal_baseline,
                'daytype': self.use_daytype_baseline
            },
            'drift_details': {
                'changed': drift_detected,
                'avg_score': self._last_avg_score,
                'adwin_delta': self._adwin_delta,
                'metric_drifts': self.last_metric_drifts,
            }
        }

        return MLDecision(
            status=status,
            confidence=ml_score,
            reasoning=reasoning,
            anomalies=anomalies,
            recommended_actions=recommended_actions,
            metadata=metadata
        )

    # ------------------------ Message utilisateur ------------------------
    def _format_user_message(
        self,
        status: str,
        conf: float,
        drift: bool,
        influencers: List[Tuple[str, float]],
        actions: List[str]
    ) -> str:
        fr = self.lang == 'fr'

        def level_txt(v: float) -> str:
            if v >= 0.8:
                return 'élevée' if fr else 'high'
            if v >= 0.5:
                return 'moyenne' if fr else 'medium'
            return 'faible' if fr else 'low'

        infl_texts = []
        for name, score in (influencers or [])[:3]:
            label = name.replace('prom.', '').replace('_', ' ')
            infl_texts.append(f"{label} ({score:.2f})")
        influencers_text = ', '.join(infl_texts) if infl_texts else ('aucun' if fr else 'none')

        drift_txt = '; dérive détectée' if (fr and drift) else '; drift detected' if drift else ''

        if status == 'SYSTEM_HEALTHY':
            return (f"✅ Système normal. Score ML: {conf:.0%} ({level_txt(conf)}){drift_txt}.") if fr else \
                   (f"✅ System normal. ML score: {conf:.0%} ({level_txt(conf)}){drift_txt}.")
        if status == 'MONITORING_REQUIRED':
            return (f"⚠️ Surveillance requise. Score ML: {conf:.0%} ({level_txt(conf)}). "
                    f"Métriques clés: {influencers_text}{drift_txt}.") if fr else \
                   (f"⚠️ Monitoring required. ML score: {conf:.0%} ({level_txt(conf)}). "
                    f"Key metrics: {influencers_text}{drift_txt}.")
        if status == 'ANOMALY_PROBABLE':
            tip = actions[0] if actions else ('Vérifier les métriques' if fr else 'Check metrics')
            return (f"🚧 Anomalie probable. Score ML: {conf:.0%} ({level_txt(conf)}). "
                    f"Focus: {influencers_text}{drift_txt}. Action: {tip}.") if fr else \
                   (f"🚧 Probable anomaly. ML score: {conf:.0%} ({level_txt(conf)}). "
                    f"Focus: {influencers_text}{drift_txt}. Action: {tip}.")
        if status == 'ANOMALY_CONFIRMED':
            tip = actions[0] if actions else ('Investiguer' if fr else 'Investigate')
            return (f"🛠️ Anomalie confirmée. Score ML: {conf:.0%} ({level_txt(conf)}). "
                    f"Focus: {influencers_text}{drift_txt}. Action: {tip}.") if fr else \
                   (f"🛠️ Confirmed anomaly. ML score: {conf:.0%} ({level_txt(conf)}). "
                    f"Focus: {influencers_text}{drift_txt}. Action: {tip}.")
        return "Info"

    # ------------------------ Logging résultats ------------------------
    def _log_results(self, result: Dict[str, Any]) -> None:
        self.observation_count += 1
        decision = result['ml_decision']
        status = decision.status
        ts = result['timestamp']
        metrics_count = result['metrics_count']
        conf = decision.confidence
        meta = decision.metadata
        drift = meta.get('drift_detected', False)
        influencers = meta.get('ml_influencers', [])

        logger.info(
            f"ML_ANALYSIS | Obs#{self.observation_count:04d} | {ts} | "
            f"Status={status} | Score={conf:.2f} | Drift={'Yes' if drift else 'No'}"
        )

        if self.user_friendly_logs:
            try:
                msg = self._format_user_message(status, conf, drift, influencers, decision.recommended_actions)
                logger.info(f"MESSAGE | {msg}")
                self.last_user_message = msg
            except Exception:
                pass

        if status != 'SYSTEM_HEALTHY':
            logger.warning("=" * 70)
            logger.warning(f"ML ANOMALY DETECTION - {ts}")
            logger.warning("=" * 70)
            logger.warning(f"Obs #{self.observation_count:04d} | Metrics: {metrics_count}")
            logger.warning(f"Status: {status} | ML Score: {conf:.2f}")
            logger.warning(f"Reasoning: {decision.reasoning}")
            if decision.anomalies:
                logger.warning(f"Anomalous metrics ({len(decision.anomalies)}):")
                for k, v in list(decision.anomalies.items())[:10]:
                    try:
                        logger.warning(f"   - {k}: {float(v):.2f}")
                    except Exception:
                        logger.warning(f"   - {k}: {v}")
            if decision.recommended_actions:
                logger.warning("Recommended actions:")
                for i, act in enumerate(decision.recommended_actions[:5], 1):
                    logger.warning(f"   {i}. {act}")
            logger.warning("=" * 70)

        self.last_result = result

        try:
            if self.latest_decision:
                if self.latest_decision_style == 'compact':
                    logger.info(
                        f"LATEST_DECISION | status={self.latest_decision.get('status')} "
                        f"score={self.latest_decision.get('score')} "
                        f"top={[ti['metric'] for ti in self.latest_decision.get('top_influencers', [])]}"
                    )
                else:
                    logger.info(f"LATEST_DECISION | {self.latest_decision}")
        except Exception:
            pass

        if status in {'ANOMALY_PROBABLE', 'ANOMALY_CONFIRMED'}:
            entry = {
                'timestamp': ts,
                'status': status,
                'confidence': conf,
                'influencers': influencers,
                'recommended_actions': decision.recommended_actions,
            }
            self.anomalies_history.append(entry)

        if self.autosave_every_obs > 0 and (self.observation_count % self.autosave_every_obs == 0):
            try:
                self.save_model_state()
                logger.info(f"Autosaved model state at obs {self.observation_count}")
            except Exception as e:
                logger.warning(f"Autosave failed: {e}")

    def _log_enhanced_results(self, result: Dict[str, Any]) -> None:
        """
        Logging enrichi avec les informations du collecteur Prometheus
        """
        # Logging classique existant
        self._log_results(result)
        
        # Logging enrichi supplémentaire
        enhanced_context = result.get("enhanced_context", {})
        collector_health = result.get("collector_health", {})
        enhanced_recommendations = result.get("enhanced_recommendations", [])
        
        # Statut collecteur
        overall_status = collector_health.get("overall_status", "unknown")
        critical_count = collector_health.get("critical_metrics", [])
        warning_count = collector_health.get("warning_metrics", [])
        
        if overall_status in ["critical", "warning"]:
            logger.warning("=" * 70)
            logger.warning(f"ANALYSE ENRICHIE PROMETHEUS + AIOPS")
            logger.warning("=" * 70)
            logger.warning(f"Statut Collecteur: {overall_status.upper()}")
            logger.warning(f"Métriques Critiques: {len(critical_count) if isinstance(critical_count, list) else critical_count}")
            logger.warning(f"Métriques en Alerte: {len(warning_count) if isinstance(warning_count, list) else warning_count}")
            
            # Top priorités
            priorities = enhanced_context.get("metric_priorities", {})
            top_priorities = sorted(priorities.items(), key=lambda x: x[1], reverse=True)[:5]
            
            if top_priorities:
                logger.warning("Top Priorités Métriques:")
                for metric, score in top_priorities:
                    logger.warning(f"   🎯 {metric}: {score:.3f}")
            
            # Recommandations enrichies
            if enhanced_recommendations:
                logger.warning("Recommandations Enrichies:")
                for i, rec in enumerate(enhanced_recommendations[:5], 1):
                    logger.warning(f"   {i}. {rec}")
            
            logger.warning("=" * 70)

    # ------------------------ Stop ------------------------
    def stop_monitoring(self):
        self.is_running = False
        logger.info("Stop requested")
        logger.info("Saving model state...")
        self.save_model_state()

    # ------------------------ Persistance ------------------------
    def save_model_state(self):
        try:
            bas_hour = dict(self.baseline_by_hour)
            bas_wdhr = dict(self.baseline_by_wd_hour)
            bas_daytype = {k: dict(v) for k, v in self.baseline_by_daytype.items()}
            hampel = dict(self.hampel_hist)
            m_hist = dict(self.metric_history)

            state = {
                'timestamp': datetime.now().isoformat(),
                'observation_count': self.observation_count,
                'version': '4.0-Enhanced+Prometheus',
                'detectors': {
                    'halfspace_trees': self.anomaly_detectors.get('halfspace_trees'),
                    'isolation_like': self.anomaly_detectors.get('isolation_like'),
                    'drift_detector': self.anomaly_detectors.get('drift_detector'),
                },
                'detector_stats': dict(self.detector_stats),
                'metric_stats': dict(self.metric_stats),
                'metric_ewma': dict(self.metric_ewma),
                'recent_history': list(self.recent_history)[-100:],
                'baseline_by_hour': bas_hour,
                'baseline_by_wd_hour': bas_wdhr,
                'baseline_by_daytype': bas_daytype,
                'hampel_hist': hampel,
                'metric_history': m_hist,
                'metric_drift': getattr(self, 'metric_drift', {}),
                'calib_stats': dict(self.calib_stats)  # FIXÉ: ajouter cette ligne
            }

            temp_path = self.model_save_path + '.tmp'
            with open(temp_path, 'wb') as f:
                pickle.dump(state, f)

            if os.path.exists(self.model_save_path):
                backup_path = self.model_save_path + '.backup'
                if os.path.exists(backup_path):
                    os.remove(backup_path)
                os.replace(self.model_save_path, backup_path)

            os.replace(temp_path, self.model_save_path)
            logger.info(f"Model saved: {self.model_save_path} (obs {self.observation_count})")
            self.last_save_time = time.time()
        except Exception as e:
            logger.warning(f"Save failed: {e}")

    def load_model_state(self):
        try:
            if not os.path.exists(self.model_save_path):
                return

            with open(self.model_save_path, 'rb') as f:
                state = pickle.load(f)

            self.observation_count = state.get('observation_count', 0)

            detectors_state = state.get('detectors', {})
            if isinstance(detectors_state, dict):
                for key in ['halfspace_trees', 'isolation_like', 'drift_detector']:
                    if detectors_state.get(key) is not None:
                        self.anomaly_detectors[key] = detectors_state[key]

            det_stats = state.get('detector_stats')
            if isinstance(det_stats, dict):
                self.detector_stats = det_stats

            stats_state = state.get('metric_stats', {})
            self.metric_stats = defaultdict(
                lambda: {
                    'mean': stats.Mean(),
                    'var': stats.Var(),
                    'min': stats.Min(),
                    'max': stats.Max(),
                    'q95': stats.Quantile(q=0.95),
                    'q90': stats.Quantile(q=0.90),
                    'q99': stats.Quantile(q=0.99),
                },
                stats_state if isinstance(stats_state, dict) else {}
            )

            self.metric_ewma = state.get('metric_ewma', {})

            hist = state.get('recent_history', [])
            if hist:
                self.recent_history.extend(hist[-self.history_size:])

            bas_hour = state.get('baseline_by_hour', {})
            self.baseline_by_hour = defaultdict(
                lambda: [EWMean(self.baseline_alpha) for _ in range(24)],
                bas_hour if isinstance(bas_hour, dict) else {}
            )

            bas_wdhr = state.get('baseline_by_wd_hour', {})
            self.baseline_by_wd_hour = defaultdict(
                lambda: [[EWMean(self.baseline_alpha) for _ in range(24)] for _ in range(7)],
                bas_wdhr if isinstance(bas_wdhr, dict) else {}
            )

            bas_daytype = state.get('baseline_by_daytype', {})
            self.baseline_by_daytype = defaultdict(
                lambda: {'weekday': [EWMean(self.baseline_alpha) for _ in range(24)],
                         'weekend': [EWMean(self.baseline_alpha) for _ in range(24)],
                         'holiday': [EWMean(self.baseline_alpha) for _ in range(24)]},
                bas_daytype if isinstance(bas_daytype, dict) else {}
            )

            hampel = state.get('hampel_hist', {})
            self.hampel_hist = defaultdict(lambda: deque(maxlen=self.hampel_window),
                                           hampel if isinstance(hampel, dict) else {})

            m_hist = state.get('metric_history', {})
            self.metric_history = defaultdict(
                lambda: deque(maxlen=max(self.robust_window, max(10, (max(self.lag_offsets, default=6) * 4)))),
                m_hist if isinstance(m_hist, dict) else {}
            )

            md = state.get('metric_drift', {})
            if isinstance(md, dict):
                self.metric_drift = md

            # FIXÉ: charger calib_stats s'il existe
            calib_state = state.get('calib_stats', {})
            if isinstance(calib_state, dict):
                self.calib_stats = defaultdict(
                    lambda: {'p10': stats.Quantile(0.10), 'p90': stats.Quantile(0.90)},
                    calib_state
                )

            logger.info(f"Model state loaded (obs: {self.observation_count})")
        except Exception as e:
            logger.warning(f"Load failed: {e}")


# ------------------------ Entrée principale ------------------------
async def main():
    logger.info("Starting AIOps Enhanced ML System")
    prometheus_url = os.getenv('PROMETHEUS_URL', 'http://localhost:9090')
    aiops = AIOpsMLSystem(prometheus_url)
    try:
        await aiops.start_monitoring()
    except KeyboardInterrupt:
        aiops.stop_monitoring()
    finally:
        logger.info("Enhanced monitoring stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass