# AI Water-Borne Disease Outbreak Prediction & Simulation System

An interactive machine learning-powered system for predicting and simulating water-borne disease outbreaks across different districts using climate, water quality, and demographic data.

## 📋 Overview

This project uses a Random Forest classifier to predict disease outbreaks 1-2 weeks in advance based on historical case data, weather patterns, water quality indicators, and sanitation metrics. The system includes an interactive web interface built with Streamlit that allows users to simulate different scenarios and visualize risk levels on an interactive map.

## 🎯 Features

- **Predictive Modeling**: Machine learning model trained on historical outbreak data
- **Interactive Simulation**: Adjust rainfall, temperature, water contamination, and sanitation factors
- **Risk Visualization**: Color-coded interactive map showing outbreak risk by district
- **Trend Analysis**: View historical case trends for individual districts
- **Real-time Alerts**: Automatic alerts for districts with high outbreak probability (>65%)
- **Comprehensive Risk Scoring**: Multi-factor risk assessment combining ML predictions with environmental factors

## 🗂️ Project Structure

```
├── app2.py                          # Streamlit web application
├── train.ipynb                      # Model training notebook
├── processed_dataset.csv            # Processed training data
├── enhanced_outbreak_dataset.csv    # Enhanced dataset with additional features
├── model.pkl                        # Trained Random Forest model (generated)
└── scaler.pkl                       # Feature scaler (generated)
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install streamlit pandas numpy scikit-learn folium streamlit-folium
```

### Training the Model

1. Open and run `train.ipynb` to train the model:
   - Loads and preprocesses data
   - Engineers features (lagged cases, weather/water risk scores)
   - Trains Random Forest classifier
   - Saves `model.pkl` and `scaler.pkl`

### Running the Application

```bash
streamlit run app2.py
```

The application will open in your browser at `http://localhost:8501`

## 📊 Data Features

### Input Features

The model uses 8 key features for prediction:

1. **cases_last_week**: Disease cases from previous week
2. **cases_last_2weeks**: Disease cases from 2 weeks ago
3. **rain_last_week**: Rainfall from previous week
4. **temp_last_week**: Temperature from previous week
5. **water_risk**: Composite score of water contamination
6. **weather_risk**: Combined rainfall and temperature impact
7. **synthetic_sanitation_score**: Sanitation infrastructure quality
8. **synthetic_population_density**: Population per area

### Engineered Risk Metrics

- **Water Risk**: `(turbidity × coliform_level) / (chlorine_residual + 0.1)`
- **Weather Risk**: `rainfall × temperature`
- **Future Risk Score**: Weighted combination of:
  - 50% ML prediction probability
  - 20% Water risk
  - 20% Weather risk
  - 10% Sanitation deficiency

## 🎮 Using the Simulation

The sidebar contains four interactive controls:

1. **Rainfall multiplier** (0.5 - 2.0): Simulate increased/decreased precipitation
2. **Temperature multiplier** (0.5 - 2.0): Model climate change scenarios
3. **Water contamination multiplier** (0.5 - 2.0): Test water quality improvements/deterioration
4. **Sanitation improvement factor** (0.5 - 2.0): Model infrastructure investments

Adjusting these factors updates the predictions and map in real-time.

## 📈 Model Performance

The Random Forest model is trained with:
- 300 decision trees
- 80/20 train-test split
- StandardScaler normalization
- Binary classification (outbreak/no outbreak)

Outbreak definition: Future cases > 1.3× current cases

## 🗺️ Map Visualization

The interactive map displays districts with color-coded risk levels:
- 🔴 **Red**: High risk (score > 0.7)
- 🟠 **Orange**: Medium risk (0.4 - 0.7)
- 🟢 **Green**: Low risk (< 0.4)

Click any marker to view the district name and risk score.

## 📋 System Requirements

- Python 3.7+
- 4GB RAM minimum
- Modern web browser with JavaScript enabled

## 🔧 Customization

### Adjusting Alert Threshold

Modify the probability threshold in `app2.py`:
```python
alerts = latest[latest['future_outbreak_probability'] > 0.65]  # Change 0.65 to desired threshold
```

### Changing Risk Score Weights

Adjust the weights in the risk score calculation:
```python
latest['future_risk_score'] = (
    0.5 * latest['future_outbreak_probability'] +  # ML prediction weight
    0.2 * latest['water_risk']/latest['water_risk'].max() +  # Water risk weight
    0.2 * latest['weather_risk']/latest['weather_risk'].max() +  # Weather risk weight
    0.1 * (1 - latest['synthetic_sanitation_score']/latest['synthetic_sanitation_score'].max())  # Sanitation weight
)
```

## 📝 Data Format

The CSV files should contain these columns:
- `date`: Date of observation
- `district`: District name
- `Cases`: Number of disease cases
- `preci`: Precipitation (mm)
- `Temp`: Temperature (°C)
- `Latitude`, `Longitude`: Geographic coordinates
- `synthetic_coliform_level`: Coliform bacteria levels
- `synthetic_chlorine_residual`: Chlorine in water supply
- `synthetic_turbidity`: Water clarity metric
- `synthetic_sanitation_score`: Sanitation quality (0-100)
- `synthetic_population_density`: Population per sq km

## 🤝 Contributing

To extend this project:
1. Add new features to the model in `train.ipynb`
2. Update the feature list in both files
3. Retrain and save the updated model
4. Test predictions in the Streamlit app

## 📄 License

This project is available for educational and research purposes.

## 🐛 Troubleshooting

**Model files not found**: Run `train.ipynb` first to generate `model.pkl` and `scaler.pkl`

**Data loading errors**: Ensure CSV files are in the same directory as `app2.py`

**Map not displaying**: Check that latitude/longitude values are valid

**Memory errors**: Reduce the dataset size or use a machine with more RAM

---

**Last Updated**: March 2026
