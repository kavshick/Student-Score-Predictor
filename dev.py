import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
import pandas as pd

def perform_clustering(data, n_clusters=3):
    """Cluster energy usage patterns into n clusters"""
    cluster_model = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = cluster_model.fit_predict(data)
    data['cluster'] = clusters
    return data, cluster_model

def detect_anomalies(data):
    """Detect anomalies in consumption data using Isolation Forest"""
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    data['anomaly'] = iso_forest.fit_predict(data[['normalized_consumption']])
    return data

def plot_clusters(data):
    """Plot clusters over time"""
    plt.figure(figsize=(12, 6))
    for c in data['cluster'].unique():
        subset = data[data['cluster'] == c]
        plt.plot(subset.index, subset['normalized_consumption'], label=f'Cluster {c}')
    plt.legend()
    plt.title('Energy Usage Clusters')
    plt.xlabel('Time')
    plt.ylabel('Normalized Consumption')
    plt.show()

def plot_anomalies(data):
    """Plot anomalies on consumption graph"""
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['normalized_consumption'], label='Consumption')
    anomalies = data[data['anomaly'] == -1]
    plt.scatter(anomalies.index, anomalies['normalized_consumption'], color='red', label='Anomalies')
    plt.legend()
    plt.title('Detected Anomalies in Energy Usage')
    plt.xlabel('Time')
    plt.ylabel('Normalized Consumption')
    plt.show()

