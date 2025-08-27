# Backend/prometheus_collector.py
import requests
import logging
import math
import time
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

def _isfinite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False

class PrometheusCollector:
    """Collecteur de métriques Prometheus pour AIOps - Version Optimisée (Métriques Disponibles Uniquement)."""

    def __init__(self, prometheus_url: str = "http://localhost:9090", timeout: int = 8):
        self.prometheus_url = prometheus_url.rstrip("/")
        self.session = requests.Session()
        self.timeout = timeout
        self.collection_start_time = None
        self.last_collection_duration = 0.0

    # ----------------------------- Helpers Prometheus -----------------------------

    def _query_instant(self, promql: str) -> Optional[Dict[str, Any]]:
        """
        Exécute /api/v1/query (instant query).
        Retourne le dict 'data' brut: {"resultType": "...", "result": ...} ou None en cas d'erreur.
        """
        try:
            logger.debug(f"🔍 Exécution requête PromQL: {promql}")
            r = self.session.get(
                f"{self.prometheus_url}/api/v1/query",
                params={"query": promql},
                timeout=self.timeout,
            )
            r.raise_for_status()
            j = r.json()
            if j.get("status") != "success":
                logger.warning(f"❌ Prometheus status != success pour: {promql}")
                return None
            logger.debug(f"✅ Requête réussie: {promql}")
            return j.get("data", {})
        except Exception as e:
            logger.error(f"💥 Requête Prometheus échouée: {e} | query={promql}")
            return None

    def _extract_values(self, data: Optional[Dict[str, Any]]) -> List[float]:
        """
        Normalise la réponse instant en liste de floats.
        - vector: list of series -> extrait chaque 'value'[1]
        - scalar: single [ts, val] -> retourne [val]
        - sinon: []
        """
        if not data:
            return []
        rtype = data.get("resultType")
        result = data.get("result")
        vals: List[float] = []

        try:
            if rtype == "vector":
                if isinstance(result, list):
                    for s in result:
                        v = s.get("value", [None, None])[1]
                        v = float(v)
                        if math.isfinite(v):
                            vals.append(v)
                    logger.debug(f"📊 Vector: {len(vals)} valeurs extraites")
            elif rtype == "scalar":
                if isinstance(result, list) and len(result) == 2:
                    v = float(result[1])
                    if math.isfinite(v):
                        vals.append(v)
                    logger.debug(f"📊 Scalar: {v}")
            else:
                logger.debug(f"⚠️ Type de résultat inattendu: {rtype}")
        except Exception as e:
            logger.error(f"💥 Erreur extraction valeurs: {e}")
            return []
        return vals

    def _scalar_or_nan(self, promql: str, reduce: str = "sum") -> float:
        """
        Retourne un scalaire à partir d'une requête instant.
        Agrège si plusieurs séries: sum|avg|max|min. Renvoie NaN si vide/non numérique.
        """
        data = self._query_instant(promql)
        vals = self._extract_values(data)
        if not vals:
            logger.debug(f"⚠️ Aucune valeur pour: {promql}")
            return math.nan
        
        result = math.nan
        if reduce == "sum":
            result = float(sum(vals))
        elif reduce == "avg":
            result = float(sum(vals) / len(vals))
        elif reduce == "max":
            result = float(max(vals))
        elif reduce == "min":
            result = float(min(vals))
        else:
            result = vals[0]
        
        logger.debug(f"📈 Métrique calculée ({reduce}): {result}")
        return result

    # ----------------------------- Collection principale -----------------------------

    def get_current_metrics(self) -> Dict[str, float]:
        """
        Collecte UNIQUEMENT les métriques disponibles et fonctionnelles.
        Total: 40 métriques confirmées comme disponibles.
        """
        self.collection_start_time = time.time()
        logger.info("🚀 Début de collecte des métriques Prometheus (métriques disponibles uniquement)")
        
        out: Dict[str, float] = {}

        # ============== CPU (4 métriques) ==============
        logger.info("🖥️ === COLLECTE MÉTRIQUES CPU ===")
        
        # 1. CPU Usage %
        cpu_idle_win = self._scalar_or_nan('avg(rate(windows_cpu_time_total{mode="idle"}[5m]))', reduce="avg")
        cpu_pct = 100.0 * max(0.0, 1.0 - cpu_idle_win) if _isfinite(cpu_idle_win) else math.nan
        if _isfinite(cpu_pct):
            logger.info(f"✅ CPU Usage: {cpu_pct:.1f}%")
        out["cpu_usage_percent"] = cpu_pct

        # 2. CPU Frequency
        cpu_freq = self._scalar_or_nan("avg(windows_cpu_core_frequency_mhz)", reduce="avg")
        if _isfinite(cpu_freq):
            logger.info(f"✅ CPU Frequency: {cpu_freq:.0f} MHz")
        out["cpu_core_freq_mhz"] = cpu_freq

        # 3. Processor Queue Length
        proc_queue = self._scalar_or_nan("avg(windows_system_processor_queue_length)", reduce="avg")
        if _isfinite(proc_queue):
            logger.info(f"✅ Processor Queue Length: {proc_queue:.2f}")
        out["processor_queue_length"] = proc_queue

        # 4. CPU Interrupts Total
        cpu_interrupts = self._scalar_or_nan("sum(rate(windows_cpu_interrupts_total[5m]))", reduce="sum")
        if _isfinite(cpu_interrupts):
            logger.info(f"✅ CPU Interrupts: {cpu_interrupts:.0f}/sec")
        out["cpu_interrupts_total_per_sec"] = cpu_interrupts

        # ============== MÉMOIRE (7 métriques) ==============
        logger.info("💾 === COLLECTE MÉTRIQUES MÉMOIRE ===")
        
        # 5. Memory Total
        mem_total = self._scalar_or_nan("sum(windows_memory_physical_total_bytes)", reduce="sum")
        if _isfinite(mem_total):
            logger.info(f"✅ Memory Total: {mem_total/1024**3:.2f} GB")
        out["memory_total_bytes"] = mem_total

        # 6. Memory Available  
        mem_available = self._scalar_or_nan("sum(windows_memory_available_bytes)", reduce="sum")
        if _isfinite(mem_available):
            logger.info(f"✅ Memory Available: {mem_available/1024**3:.2f} GB")
        out["memory_available_bytes"] = mem_available

        # 7. Memory Usage % (calculé)
        mem_used = math.nan
        mem_pct = math.nan
        if _isfinite(mem_total) and _isfinite(mem_available) and mem_total > 0:
            mem_used = max(0.0, mem_total - mem_available)
            mem_pct = 100.0 * (mem_used / mem_total)
            logger.info(f"✅ Memory Usage: {mem_used/1024**3:.2f} GB ({mem_pct:.1f}%)")
        out["memory_used_bytes"] = mem_used
        out["memory_usage_percent"] = mem_pct

        # 8. Swap/Commit Total
        swap_total = self._scalar_or_nan("sum(windows_memory_commit_limit)", reduce="sum")
        if _isfinite(swap_total):
            logger.info(f"✅ Commit Limit: {swap_total/1024**3:.2f} GB")
        out["swap_total_bytes"] = swap_total

        # 9. Swap/Commit Used
        swap_used = self._scalar_or_nan("sum(windows_memory_committed_bytes)", reduce="sum")
        swap_pct = math.nan
        if _isfinite(swap_total) and _isfinite(swap_used) and swap_total > 0:
            swap_pct = 100.0 * (swap_used / swap_total)
            logger.info(f"✅ Commit Usage: {swap_used/1024**3:.2f} GB ({swap_pct:.1f}%)")
        out["swap_used_bytes"] = swap_used
        out["swap_usage_percent"] = swap_pct

        # 10. Memory Pool Paged
        pool_paged = self._scalar_or_nan("sum(windows_memory_pool_paged_bytes)", reduce="sum")
        if _isfinite(pool_paged):
            logger.info(f"✅ Memory Pool Paged: {pool_paged/1024**2:.0f} MB")
        out["memory_pool_paged_bytes"] = pool_paged

        # 11. Memory Pool NonPaged
        pool_nonpaged = self._scalar_or_nan("sum(windows_memory_pool_nonpaged_bytes)", reduce="sum")
        if _isfinite(pool_nonpaged):
            logger.info(f"✅ Memory Pool NonPaged: {pool_nonpaged/1024**2:.0f} MB")
        out["memory_pool_nonpaged_bytes"] = pool_nonpaged

        # ============== DISQUE (5 métriques) ==============
        logger.info("💽 === COLLECTE MÉTRIQUES DISQUE ===")
        
        # 12. Disk Usage %
        disk_usage = self._scalar_or_nan(
            "avg((1 - (windows_logical_disk_free_bytes / windows_logical_disk_size_bytes)) * 100)",
            reduce="avg",
        )
        if _isfinite(disk_usage):
            logger.info(f"✅ Disk Usage: {disk_usage:.1f}%")
        out["disk_usage_percent"] = disk_usage

        # 13. Disk Total Capacity
        disk_total = self._scalar_or_nan("sum(windows_logical_disk_size_bytes)", reduce="sum")
        if _isfinite(disk_total):
            logger.info(f"✅ Disk Total: {disk_total/1024**3:.2f} GB")
        out["disk_total_bytes"] = disk_total

        # 14. Disk Read Rate
        disk_read_bps = self._scalar_or_nan("sum(rate(windows_logical_disk_read_bytes_total[5m]))", reduce="sum")
        if _isfinite(disk_read_bps):
            logger.info(f"✅ Disk Read: {disk_read_bps/1024**2:.2f} MB/s")
        out["disk_read_bytes_per_sec"] = disk_read_bps

        # 15. Disk Write Rate
        disk_write_bps = self._scalar_or_nan("sum(rate(windows_logical_disk_write_bytes_total[5m]))", reduce="sum")
        if _isfinite(disk_write_bps):
            logger.info(f"✅ Disk Write: {disk_write_bps/1024**2:.2f} MB/s")
        out["disk_write_bytes_per_sec"] = disk_write_bps

        # 16. Disk Read Latency
        read_latency_rate = self._scalar_or_nan("sum(rate(windows_logical_disk_read_latency_seconds_total[5m]))", reduce="sum")
        read_ops_rate = self._scalar_or_nan("sum(rate(windows_logical_disk_reads_total[5m]))", reduce="sum")
        read_latency = math.nan
        if _isfinite(read_latency_rate) and _isfinite(read_ops_rate) and read_ops_rate > 0:
            read_latency = read_latency_rate / read_ops_rate
            logger.info(f"✅ Disk Read Latency: {read_latency*1000:.1f} ms")
        out["logical_disk_read_latency_seconds"] = read_latency

        # ============== DISQUE AUTRES (métriques bonus) ==============
        # 17. Disk Write Latency  
        write_latency_rate = self._scalar_or_nan("sum(rate(windows_logical_disk_write_latency_seconds_total[5m]))", reduce="sum")
        write_ops_rate = self._scalar_or_nan("sum(rate(windows_logical_disk_writes_total[5m]))", reduce="sum")
        write_latency = math.nan
        if _isfinite(write_latency_rate) and _isfinite(write_ops_rate) and write_ops_rate > 0:
            write_latency = write_latency_rate / write_ops_rate
            logger.info(f"✅ Disk Write Latency: {write_latency*1000:.1f} ms")
        out["logical_disk_write_latency_seconds"] = write_latency

        # 18. Disk Read IOPS
        disk_read_iops = self._scalar_or_nan("sum(rate(windows_logical_disk_reads_total[5m]))", reduce="sum")
        if _isfinite(disk_read_iops):
            logger.info(f"✅ Disk Read IOPS: {disk_read_iops:.1f}")
        out["disk_read_iops"] = disk_read_iops

        # 19. Disk Write IOPS
        disk_write_iops = self._scalar_or_nan("sum(rate(windows_logical_disk_writes_total[5m]))", reduce="sum")
        if _isfinite(disk_write_iops):
            logger.info(f"✅ Disk Write IOPS: {disk_write_iops:.1f}")
        out["disk_write_iops"] = disk_write_iops

        # 20. Disk Used Bytes (calculé)
        disk_used = math.nan
        if _isfinite(disk_total):
            disk_free = self._scalar_or_nan("sum(windows_logical_disk_free_bytes)", reduce="sum")
            if _isfinite(disk_free):
                disk_used = max(0.0, disk_total - disk_free)
                logger.info(f"✅ Disk Used: {disk_used/1024**3:.2f} GB")
        out["disk_used_bytes"] = disk_used

        # 21. Disk Queue Length
        disk_queue = self._scalar_or_nan("avg(windows_logical_disk_requests_queued)", reduce="avg")
        if _isfinite(disk_queue):
            logger.info(f"✅ Disk Queue: {disk_queue:.2f} requests")
        out["logical_disk_requests_queued"] = disk_queue

        # ============== RÉSEAU (4 métriques) ==============
        logger.info("🌐 === COLLECTE MÉTRIQUES RÉSEAU ===")
        
        # 22. Network Total Traffic
        net_total_bps = self._scalar_or_nan("sum(rate(windows_net_bytes_total[5m]))", reduce="sum")
        if _isfinite(net_total_bps):
            logger.info(f"✅ Network Total: {net_total_bps/1024**2:.2f} MB/s")
        out["network_bytes_total_per_sec"] = net_total_bps

        # 23. Network Receive
        net_rx_bps = self._scalar_or_nan("sum(rate(windows_net_bytes_received_total[5m]))", reduce="sum")
        if _isfinite(net_rx_bps):
            logger.info(f"✅ Network RX: {net_rx_bps/1024**2:.2f} MB/s")
        out["network_receive_bytes_per_sec"] = net_rx_bps

        # 24. Network Transmit
        net_tx_bps = self._scalar_or_nan("sum(rate(windows_net_bytes_sent_total[5m]))", reduce="sum")
        if _isfinite(net_tx_bps):
            logger.info(f"✅ Network TX: {net_tx_bps/1024**2:.2f} MB/s")
        out["network_transmit_bytes_per_sec"] = net_tx_bps

        # 25. Network Errors
        net_errors = self._scalar_or_nan(
            "sum(rate(windows_net_packets_received_errors_total[5m])) + "
            "sum(rate(windows_net_packets_outbound_errors_total[5m]))",
            reduce="sum",
        )
        if _isfinite(net_errors):
            logger.info(f"✅ Network Errors: {net_errors:.2f}/sec")
        out["network_errors_per_sec"] = net_errors

        # ============== RÉSEAU AUTRES (métriques bonus) ==============
        # 26. Network RX Packets
        net_rx_pps = self._scalar_or_nan("sum(rate(windows_net_packets_received_total[5m]))", reduce="sum")
        if _isfinite(net_rx_pps):
            logger.info(f"✅ Network RX Packets: {net_rx_pps:.1f} pps")
        out["network_receive_packets_per_sec"] = net_rx_pps

        # 27. Network TX Packets
        net_tx_pps = self._scalar_or_nan("sum(rate(windows_net_packets_sent_total[5m]))", reduce="sum")
        if _isfinite(net_tx_pps):
            logger.info(f"✅ Network TX Packets: {net_tx_pps:.1f} pps")
        out["network_transmit_packets_per_sec"] = net_tx_pps

        # 28. Network Output Queue
        net_queue = self._scalar_or_nan("max(windows_net_output_queue_length_packets)", reduce="max")
        if _isfinite(net_queue):
            logger.info(f"✅ Network Output Queue: {net_queue:.0f} packets")
        out["net_output_queue_length_packets"] = net_queue

        # ============== SYSTÈME (4 métriques) ==============
        logger.info("⚙️ === COLLECTE MÉTRIQUES SYSTÈME ===")
        
        # 29. Uptime
        uptime = self._get_uptime_safely()
        if _isfinite(uptime):
            days = uptime / 86400
            logger.info(f"✅ Uptime: {days:.1f} jours ({uptime:.0f} secondes)")
        out["uptime_seconds"] = uptime

        # 30. Processes Total
        processes = self._scalar_or_nan("sum(windows_system_processes)", reduce="sum")
        if _isfinite(processes):
            logger.info(f"✅ Processes: {processes:.0f}")
        out["processes_total"] = processes

        # 31. Threads Total
        threads = self._scalar_or_nan("sum(windows_system_threads)", reduce="sum")
        if _isfinite(threads):
            logger.info(f"✅ Threads: {threads:.0f}")
        out["threads_total"] = threads

        # 32. Exception Dispatches
        exceptions = self._scalar_or_nan("sum(rate(windows_system_exception_dispatches_total[5m]))", reduce="sum")
        if _isfinite(exceptions):
            logger.info(f"✅ Exception Dispatches: {exceptions:.0f}/sec")
        out["system_exception_dispatches_per_sec"] = exceptions

        # ============== SYSTÈME AUTRES (métriques bonus) ==============
        # 33. Context Switches
        ctx_switches = self._scalar_or_nan("sum(rate(windows_system_context_switches_total[5m]))", reduce="sum")
        if _isfinite(ctx_switches):
            logger.info(f"✅ Context Switches: {ctx_switches:.0f}/sec")
        out["context_switches_per_sec"] = ctx_switches

        # 34. System Calls
        sys_calls = self._scalar_or_nan("sum(rate(windows_system_system_calls_total[5m]))", reduce="sum")
        if _isfinite(sys_calls):
            logger.info(f"✅ System Calls: {sys_calls:.0f}/sec")
        out["system_calls_per_sec"] = sys_calls

        # 35. System Interrupts
        interrupts = self._scalar_or_nan("sum(rate(windows_system_interrupts_total[5m]))", reduce="sum")
        if _isfinite(interrupts):
            logger.info(f"✅ System Interrupts: {interrupts:.0f}/sec")
        out["interrupts_per_sec"] = interrupts

        # ============== CPU AUTRES (métriques bonus) ==============
        # 36. CPU DPCs
        cpu_dpcs = self._scalar_or_nan("sum(rate(windows_cpu_dpcs_total[5m]))", reduce="sum")
        if _isfinite(cpu_dpcs):
            logger.info(f"✅ CPU DPCs: {cpu_dpcs:.0f}/sec")
        out["cpu_dpcs_per_sec"] = cpu_dpcs

        # 37. CPU Clock Interrupts
        cpu_clock_interrupts = self._scalar_or_nan("sum(rate(windows_cpu_clock_interrupts_total[5m]))", reduce="sum")
        if _isfinite(cpu_clock_interrupts):
            logger.info(f"✅ CPU Clock Interrupts: {cpu_clock_interrupts:.0f}/sec")
        out["cpu_clock_interrupts_per_sec"] = cpu_clock_interrupts

        # 38. CPU Idle Break Events
        cpu_idle_breaks = self._scalar_or_nan("sum(rate(windows_cpu_idle_break_events_total[5m]))", reduce="sum")
        if _isfinite(cpu_idle_breaks):
            logger.info(f"✅ CPU Idle Break Events: {cpu_idle_breaks:.0f}/sec")
        out["cpu_idle_break_events_per_sec"] = cpu_idle_breaks

        # ============== MÉMOIRE AUTRES (métriques bonus) ==============
        # 39. Memory Cache
        mem_cache = self._scalar_or_nan("sum(windows_memory_cache_bytes)", reduce="sum")
        if _isfinite(mem_cache):
            logger.info(f"✅ Memory Cache: {mem_cache/1024**3:.2f} GB")
        out["memory_cache_bytes"] = mem_cache

        # 40. Memory Free (Physical)
        mem_free = self._scalar_or_nan("sum(windows_memory_physical_free_bytes)", reduce="sum")
        if _isfinite(mem_free):
            logger.info(f"✅ Memory Free: {mem_free/1024**3:.2f} GB")
        out["memory_physical_free_bytes"] = mem_free

        self.last_collection_duration = time.time() - self.collection_start_time
        logger.info(f"✅ === COLLECTE TERMINÉE en {self.last_collection_duration:.2f}s ===")
        logger.info(f"📊 Total: {len(out)} métriques collectées (toutes disponibles)")
        
        return out

    def _get_uptime_safely(self) -> float:
        """Calcul uptime robuste - méthodes multiples"""
        # Méthode 1: Boot timestamp Windows
        boot_time = self._scalar_or_nan("windows_system_boot_time_timestamp", reduce="max")
        if _isfinite(boot_time):
            now = time.time()
            uptime = max(0.0, now - boot_time)
            logger.debug(f"✅ Uptime calculé via boot_time: {uptime}s")
            return uptime
        
        # Méthode 2: Process le plus ancien (approximation)
        oldest_process = self._scalar_or_nan("min(windows_process_start_time_seconds_timestamp)", reduce="min")
        if _isfinite(oldest_process):
            now = time.time()
            uptime = max(0.0, now - oldest_process)
            logger.debug(f"✅ Uptime estimé via oldest process: {uptime}s")
            return uptime
        
        logger.debug("❌ Impossible de calculer uptime")
        return math.nan

    # ----------------------------- Affichage Optimisé -----------------------------

    def print_metrics_summary(self, metrics: Dict[str, float]) -> None:
        """Affiche un résumé optimisé des métriques disponibles uniquement"""
        print("\n" + "="*60)
        print("📊 MÉTRIQUES PROMETHEUS - VERSION OPTIMISÉE")
        print("="*60)
        
        # Statistiques générales
        total_metrics = len(metrics)
        valid_metrics = sum(1 for v in metrics.values() if _isfinite(v))
        
        print(f"\n📈 STATISTIQUES:")
        print(f"   Total métriques: {total_metrics}")
        print(f"   Métriques valides: {valid_metrics} ({valid_metrics/total_metrics*100:.1f}%)")
        print(f"   Durée collecte: {self.last_collection_duration:.2f}s")
        
        # Affichage par catégories (métriques disponibles uniquement)
        categories = {
            "🖥️ CPU": [
                "cpu_usage_percent", "cpu_core_freq_mhz", "processor_queue_length", 
                "cpu_interrupts_total_per_sec", "cpu_dpcs_per_sec", 
                "cpu_clock_interrupts_per_sec", "cpu_idle_break_events_per_sec"
            ],
            
            "💾 MÉMOIRE": [
                "memory_total_bytes", "memory_usage_percent", "memory_available_bytes", 
                "memory_used_bytes", "swap_total_bytes", "swap_usage_percent", 
                "memory_pool_paged_bytes", "memory_pool_nonpaged_bytes",
                "memory_cache_bytes", "memory_physical_free_bytes"
            ],
            
            "💽 DISQUE": [
                "disk_usage_percent", "disk_total_bytes", "disk_used_bytes",
                "disk_read_bytes_per_sec", "disk_write_bytes_per_sec", 
                "disk_read_iops", "disk_write_iops",
                "logical_disk_read_latency_seconds", "logical_disk_write_latency_seconds",
                "logical_disk_requests_queued"
            ],
            
            "🌐 RÉSEAU": [
                "network_bytes_total_per_sec", "network_receive_bytes_per_sec", 
                "network_transmit_bytes_per_sec", "network_receive_packets_per_sec",
                "network_transmit_packets_per_sec", "network_errors_per_sec",
                "net_output_queue_length_packets"
            ],
            
            "⚙️ SYSTÈME": [
                "uptime_seconds", "processes_total", "threads_total", 
                "system_exception_dispatches_per_sec", "context_switches_per_sec",
                "system_calls_per_sec", "interrupts_per_sec"
            ]
        }
        
        for category, metric_names in categories.items():
            print(f"\n{category}")
            print("-" * 40)
            
            valid_in_category = 0
            for metric_name in metric_names:
                value = metrics.get(metric_name, math.nan)
                
                if _isfinite(value):
                    valid_in_category += 1
                    # Formatage intelligent selon le type de métrique
                    if "bytes" in metric_name:
                        if value >= 1024**4:  # TB
                            formatted = f"{value/1024**4:.2f} TB"
                        elif value >= 1024**3:  # GB
                            formatted = f"{value/1024**3:.2f} GB"
                        elif value >= 1024**2:  # MB
                            formatted = f"{value/1024**2:.2f} MB"
                        else:
                            formatted = f"{value:.0f} bytes"
                    elif "percent" in metric_name:
                        formatted = f"{value:.1f}%"
                    elif "per_sec" in metric_name:
                        if "bytes" in metric_name:
                            formatted = f"{value/1024**2:.2f} MB/s"
                        else:
                            formatted = f"{value:.1f}/s"
                    elif "seconds" in metric_name and "latency" in metric_name:
                        formatted = f"{value*1000:.1f} ms"
                    elif metric_name == "uptime_seconds" and value > 86400:
                        formatted = f"{value/86400:.1f} jours"
                    elif "mhz" in metric_name:
                        formatted = f"{value:.0f} MHz"
                    else:
                        formatted = f"{value:.2f}"
                    
                    print(f"   ✅ {metric_name:35} {formatted:>12}")
            
            print(f"   📊 Disponibles: {valid_in_category}/{len(metric_names)} ({valid_in_category/len(metric_names)*100:.0f}%)")

        print("="*60)

    # ----------------------------- Utilitaires -----------------------------

    def test_connection(self) -> bool:
        """Test la connexion à Prometheus."""
        try:
            logger.info("🔌 Test connexion Prometheus...")
            r = self.session.get(
                f"{self.prometheus_url}/api/v1/query",
                params={"query": "up"},
                timeout=self.timeout,
            )
            r.raise_for_status()
            logger.info("✅ Connexion Prometheus réussie")
            return True
        except Exception as e:
            logger.error(f"❌ Connexion Prometheus échouée: {e}")
            return False


if __name__ == "__main__":
    # Configuration logging
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("prometheus_collector.log")
        ]
    )
    
    print("🚀 Collecteur Prometheus AIOps - Version Optimisée")
    print("=" * 50)
    
    collector = PrometheusCollector()
    
    # Test de connexion
    if collector.test_connection():
        print("✅ Connexion Prometheus OK")
        
        # Collecte complète
        print("\n📊 Collecte des 40 métriques disponibles...")
        metrics = collector.get_current_metrics()
        
        # Résumé optimisé
        collector.print_metrics_summary(metrics)
        
    else:
        print("❌ Connexion Prometheus échouée - Vérifiez la configuration")