# Day 7: K-Means Clustering with PCA Visualization

## 📌 Overview
This project demonstrates **K-Means Clustering**, an **unsupervised learning** algorithm, on the *Mall Customers* dataset.

We:
- Scaled features for better clustering
- Used the **Elbow Method** to determine the optimal number of clusters (`k`)
- Reduced dimensions using **PCA** for visualization

---

## 🔹 What is K-Means?
**K-Means** partitions data into `k` clusters, minimizing the distance between data points and their assigned cluster centroid.

**Steps:**
1. Choose number of clusters `k`
2. Randomly place centroids
3. Assign points to nearest centroid
4. Recompute centroids
5. Repeat until convergence

---

## 📊 Dataset
- **Source:** Mall_Customers.csv  
- **Features used:** Annual Income (k$), Spending Score (1–100)  

---
