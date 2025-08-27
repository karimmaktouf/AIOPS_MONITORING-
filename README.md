# 🛠️ AIOPS_MONITORING

**End-of-Internship Project – From Classical Monitoring to AI-Powered Anomaly Detection**  

This project transforms **classical infrastructure monitoring** into an **intelligent, self-learning AIOps system**.  
It combines traditional monitoring (Prometheus + Grafana) with an ML-based anomaly detection engine, an API, and an interactive dashboard.
## 📂 Project Structure

The project is organized into two main parts. The **`aiops_monitoring/`** folder contains the core implementation:  
- `AIOPS_MODEL.py` for the ML-based anomaly detection engine,  
- `api.py` which exposes decisions through a FastAPI backend,  
- `dashboard.py` providing a Streamlit interface for visualization,  
- `prometheus_collector.py` to fetch and normalize metrics from Prometheus,  
- `requirements.txt` listing the Python dependencies, and  
- `latest_decision.json` as an example of generated model output.  

The **`prometheus/`** folder contains the Prometheus configuration (`prometheus.yml`) used to scrape system metrics.  

At the root level, the project includes a **`docker-compose.yml`** file for orchestrating Prometheus, Grafana, and the API services, as well as helper scripts like `update_ip.py` (to automatically update the host IP inside Prometheus configuration and restart the service), `update_prometheus_ip.bat` (Windows batch version), and `last_known_ip.txt` (to store the last detected IP). A `.gitignore` file is also included to filter unnecessary files from version control.
## 🚀 Features

### 📊 Phase 1: Classical Monitoring
- Setup of a **Prometheus + Grafana stack** for system monitoring  
- Integration of the **Windows Exporter** to collect host-level metrics  
- Creation of dashboards based on **static thresholds**  
- Identified the main limitation: static rules lead to many **false positives** and cannot adapt to changing environments  

### 🤖 Phase 2: Intelligent AIOps System
- Development of an **ensemble anomaly detection system** combining 5 algorithms (HalfSpace Trees, Isolation Forest, statistical detectors, etc.)  
- Implementation of **adaptive temporal baselines** (EMA smoothing, weekday/weekend learning) for continuous adaptation  
- Creation of a **FastAPI backend** exposing AI-driven monitoring decisions through REST endpoints  
- Development of a **Streamlit dashboard** providing interactive and explainable visualizations of anomalies  
- Integration of **correlation analysis** and **counterfactual explanations** to propose actionable recommendations  
- Continuous learning process → significantly **reduced false positives** and earlier detection of anomalies before they become critical
## ⚙️ Tech Stack

This project brings together a modern stack of monitoring and AI technologies:

- **Python** → main programming language  
- **FastAPI** → lightweight backend to expose monitoring decisions as REST endpoints  
- **Streamlit** → interactive dashboard for visualization and anomaly insights  
- **River ML** → online machine learning library used for real-time anomaly detection  
- **Prometheus** → collection of 40+ system metrics (CPU, memory, disk, network, etc.)  
- **Grafana** → classical dashboards and visualization of metrics  
- **Docker Compose** → orchestration of Prometheus, Grafana, and the API services  
- **Windows Exporter** → collection of Windows host metrics for Prometheus  
- **Plotly / Pandas / Numpy** → data processing and advanced visualization
- ## 📜 License

This project is licensed under the **MIT License**.  
You are free to use, modify, and distribute this code for both personal and commercial purposes, as long as the license terms are respected.

---

## 🌟 Key Achievement

This project successfully shifted monitoring practices from **reactive** to **proactive intelligence**:  
- Anomalies are now detected **before incidents occur**, enabling preventive actions  
- ML confidence scoring significantly **reduced false positives** by learning normal behavior patterns  
- Correlation and counterfactual analysis provide **actionable recommendations** instead of simple alerts  

Overall, the system demonstrates how **AI can revolutionize DevOps monitoring**, turning raw data into meaningful insights for smarter operations.  

-  



