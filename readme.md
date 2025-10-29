This is my submission for the NexGen Logistics Innovation Challenge, focusing on **Option 1: The Predictive Delivery Optimizer**.

## My Core Insight

After loading and analyzing the provided data, I came to a critical insight that shaped my entire project:

**The dataset for completed orders (150) is too small to build a highly accurate, automated predictive model.** My tests with various models (`RandomForest`, `LogisticRegression`, and hyperparameter tuning) showed unstable accuracy, which is a classic sign of overfitting on a small dataset.

Therefore, I shifted the project's focus from "pure prediction" to "actionable intelligence." The tool I built is a **Decision Support Dashboard** that empowers managers by:
1.  Using **Explainable AI** to show *why* an order is at risk, not just *if*.
2.  Combining **all 7 datasets** into a single holistic view of operations, which provides immediate, reliable value.

## Features

This is a multi-page Streamlit application.

### Page 1: Predictive Optimizer
* **Interactive Dashboard:** A high-level view of on-time rates, customer ratings, and delay percentages, all filterable by segment, priority, and origin.
* **Explainable AI (XAI) Risk Check:**
    * Managers can enter the details for a new order.
    * The tool provides a **risk score** (e.g., "68% Risk of Delay").
    * More importantly, it provides the **Top 3 Risk Factors** (e.g., "1. Priority: Express", "2. Carrier: SpeedyLogistics") so the manager can make an informed decision.

### Page 2: Operational Analysis
This page provides a 360-degree view of the business by visualizing the *other* datasets.
* **Cost Analysis:** An interactive treemap identifies our biggest cost drivers (fuel, labor, etc.) from `cost_breakdown.csv`.
* **Fleet Status:** Pie charts and bar charts show vehicle availability, status, and average CO2 emissions from `vehicle_fleet.csv`.
* **Inventory Levels:** A bar chart tracks current stock vs. reorder levels for each warehouse, pulled from `warehouse_inventory.csv`.

## How to Run This

1.  **Folder Setup:**
    * Place all 7 CSV files into a folder named `data`.
    * Place `train.py`, `app.py`, and `requirements.txt` in the main directory (outside the `data` folder).

2.  **Install Requirements:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Train the Model (Run this first!):**
    * This script creates the `delivery_model.pkl` and `feature_names.pkl` files that the app needs.
    ```bash
    python train.py
    ```

4.  **Run the Streamlit App:**
    ```bash
    streamlit run app.py
    ```
    The multi-page app will open in your browser!