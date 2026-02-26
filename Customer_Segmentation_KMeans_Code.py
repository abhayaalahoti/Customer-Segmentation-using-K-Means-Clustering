# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 13:41:34 2026

@author: Amol Gaikwad
"""

# =========================================

# K-Means Clustering with Silhouette Score

# Dataset: Mall Customer Segmentation (Kaggle)

# =========================================

     

# -------- Step 1: Import required libraries --------

import pandas as pd                     # For data handling

import numpy as np                      # For numerical operations

import matplotlib.pyplot as plt         # For visualization



from sklearn.cluster import KMeans      # K-Means algorithm

from sklearn.preprocessing import StandardScaler  # For feature scaling

from sklearn.metrics import silhouette_score      # For cluster evaluation





# -------- Step 2: Load the dataset --------

# Make sure Mall_Customers.csv is in the same folder

df = pd.read_csv("C:/Users/dell/Downloads/Mall_Customers.csv")



# Display first 5 rows to understand data structure

print(df.head())





# -------- Step 3: Select features for clustering --------

# Using Annual Income and Spending Score for customer segmentation

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]



print(X.head())





# -------- Step 4: Feature Scaling --------

# K-Means is distance-based, so scaling is mandatory

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)


# Add cluster labels to original dataframe

df['Cluster'] = clusters
# df['X_scaled']=X_scaled
# X_1=df[['Annual Income (k$)', 'Spending Score (1-100)','X_scaled','Cluster']]



# -------- Step 5: Elbow Method to find optimal K --------

wcss = []  # Within Cluster Sum of Squares



for k in range(2, 11):

    kmeans = KMeans(n_clusters=k, random_state=42)

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)  # inertia_ gives WCSS value



# Plot Elbow Curve

plt.plot(range(1, 10), wcss)

plt.xlabel("Number of Clusters (K)")

plt.ylabel("WCSS")

plt.title("Elbow Method for Optimal K")

plt.show()





# -------- Step 6: Apply K-Means with chosen K --------

# From elbow method, K = 5 is usually optimal

kmeans = KMeans(n_clusters=5, random_state=42)  #Double use



# Fit the model and predict cluster labels

clusters = kmeans.fit_predict(X_scaled)  #Double use



# Add cluster labels to original dataframe

df['Cluster'] = clusters  #Double use


print(df.head())


# -------- Step 7: Evaluate clustering using Silhouette Score --------

# Silhouette score measures how well points fit within their cluster

sil_score = silhouette_score(X_scaled, clusters)



print("Silhouette Score:", sil_score)





# -------- Step 8: Visualize the clusters --------

plt.figure(figsize=(8, 6))



plt.scatter(

    X.iloc[:, 0],            # Annual Income

    X.iloc[:, 1],            # Spending Score

    c=clusters               # Cluster labels as colors

)



plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score (1-100)")

plt.title("Customer Segmentation using K-Means")

plt.show()