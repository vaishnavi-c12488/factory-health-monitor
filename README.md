# 🏭 Factory Machine Health Monitor

A predictive maintenance system that monitors factory machines and predicts potential failures before they occur using machine learning.

## 📋 Overview

This project implements a complete ML pipeline for factory machine health monitoring, from data generation and model training to deployment as an interactive Streamlit dashboard.

### Key Features

- **Predictive Analytics**: Machine learning model predicts failure risk based on sensor data
- **Real-time Monitoring**: Interactive dashboard showing machine health status
- **Multiple Visualizations**: Temperature, vibration, pressure trends with moving averages
- **Adjustable Thresholds**: Customizable risk threshold for alerts
- **Complete Pipeline**: From data generation to deployment

## 📁 Project Structure

```
factory machine project/
├── Factory_Machine_Downtime_Predictor.ipynb  # ML pipeline development (Colab)
├── dashboard.py                                # Streamlit deployment app
├── failure_predictor.pkl                      # Trained ML model
├── machine_data_advanced.csv                  # Sample dataset (720KB, 5760 readings)
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/vaishnavi-c12488/factory-health-monitor.git
cd factory-health-monitor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Dashboard

1. Make sure all files are in the same directory:
   - `dashboard.py`
   - `failure_predictor.pkl`
   - `machine_data_advanced.csv`

2. Run the Streamlit app:
```bash
streamlit run dashboard.py
```

3. Open your browser to `http://localhost:8501`

## 📊 How It Works

### Data

The dataset (`machine_data_advanced.csv`) contains:
- **8 machines** monitored over 30 days
- **Hourly readings** of:
  - Temperature (°F)
  - Vibration (units)
  - Pressure (PSI)
  - Runtime hours
- **Failure labels**: Historical failure events flagged

### Model

The ML model (`failure_predictor.pkl`) was trained using:
- **Features**: Raw sensor data + engineered features
  - 24-hour moving averages for temperature, vibration, pressure
  - Pressure delta (change over 1 hour)
  - Temperature ratio (current / 24h average)
- **Algorithm**: Random Forest Classifier
- **Performance**: High precision in predicting pre-failure states (72-hour warning)

### Dashboard Features

1. **Machine Selector**: Choose any machine to view detailed analytics
2. **Status Panel**:
   - Current health status (Healthy / At Risk / Failed)
   - Temperature with 24h average comparison
   - Risk score percentage
   - Runtime hours
3. **Adjustable Threshold**: Slider to customize risk sensitivity
4. **Trend Charts**:
   - Temperature over time with warning threshold
   - Vibration over time with warning threshold
   - Risk score evolution
5. **At-Risk Machines Table**: List of machines exceeding threshold
6. **Raw Data View**: Expandable table showing recent readings

## 🔧 Development

The complete ML pipeline development, including:
- Synthetic data generation
- Exploratory data analysis
- Feature engineering
- Model training and evaluation
- Hyperparameter tuning

...is documented in `Factory_Machine_Downtime_Predictor.ipynb` (Google Colab notebook).

To retrain the model:
1. Open the notebook in Google Colab
2. Run all cells sequentially
3. Download the new `failure_predictor.pkl` and replace the existing one

## 📈 Future Enhancements

- [ ] Multi-factory support
- [ ] Real-time sensor integration (API/WebSocket)
- [ ] Anomaly detection for unknown failure modes
- [ ] Automated alert notifications (email/Slack)
- [ ] Historical performance analytics
- [ ] Model performance monitoring dashboard

## 📝 License

MIT License - feel free to use and modify!

## 👤 Author

**Vaishnavi Chavan**
- GitHub: [@vaishnavi-c12488](https://github.com/vaishnavi-c12488)

## 🙋 Support

Open an issue for any questions or suggestions!

---

**Made with ❤️ for Industry 4.0**
