{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "8bc8a1de",
   "metadata": {},
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "00b37883",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Data handling\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "\n",
    "# Machine Learning\n",
    "from sklearn.datasets import load_iris\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import accuracy_score, confusion_matrix, classification_report\n",
    "\n",
    "# Visualization\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6f6d4e3b",
   "metadata": {},
   "outputs": [],
   "source": [
    "iris = load_iris()\n",
    "X = iris.data\n",
    "y = iris.target\n",
    "\n",
    "# Optional: Convert to DataFrame\n",
    "df = pd.DataFrame(X, columns=iris.feature_names)\n",
    "df['species'] = y\n",
    "df.head()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "cf6392a8",
   "metadata": {},
   "source": [
    "### Step 1: Import Libraries\n",
    "We import pandas and numpy for data handling, scikit-learn for machine learning, and matplotlib & seaborn for visualization.\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "5ca1f765",
   "metadata": {},
   "source": [
    "### Step 2: Load Dataset\n",
    "We load the Iris dataset from scikit-learn. Features are Sepal/Petal length & width; target is species (Setosa, Versicolor, Virginica).\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "591a077d",
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "03fdf662",
   "metadata": {},
   "source": [
    "### Step 3: Split Dataset\n",
    "We split the data into training and testing sets (80% train, 20% test) to evaluate the model.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9be1b1c7",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "92f6e738",
   "metadata": {},
   "outputs": [],
   "source": [
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "804cab7f",
   "metadata": {},
   "source": [
    "### Step 4: Feature Scaling\n",
    "We scale features to have mean=0 and standard deviation=1 to improve model performance.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1df96a40",
   "metadata": {},
   "outputs": [],
   "source": [
    "model = RandomForestClassifier(n_estimators=100, random_state=42)\n",
    "model.fit(X_train_scaled, y_train)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "fd75c10d",
   "metadata": {},
   "source": [
    "### Step 5: Train the Model\n",
    "We train a Random Forest Classifier on the scaled training data.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "76008d33",
   "metadata": {},
   "outputs": [],
   "source": [
    "y_pred = model.predict(X_test_scaled)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "33878ff5",
   "metadata": {},
   "source": [
    "### Step 6: Make Predictions\n",
    "We use the trained model to predict the species for the test data.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a05cd5cd",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"Accuracy:\", accuracy_score(y_test, y_pred))\n",
    "\n",
    "cm = confusion_matrix(y_test, y_pred)\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)\n",
    "plt.xlabel(\"Predicted\")\n",
    "plt.ylabel(\"Actual\")\n",
    "plt.show()\n",
    "\n",
    "print(classification_report(y_test, y_pred, target_names=iris.target_names))\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "2d4bdb9d",
   "metadata": {},
   "source": [
    "### Step 7: Evaluate Model\n",
    "We evaluate the model using accuracy, confusion matrix, and classification report.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f85ed13e",
   "metadata": {},
   "outputs": [],
   "source": [
    "new_samples = [[5.1, 3.5, 1.4, 0.2], [6.2, 2.9, 4.3, 1.3], [6.5, 3.0, 5.8, 2.2]]\n",
    "new_samples_scaled = scaler.transform(new_samples)\n",
    "predictions = model.predict(new_samples_scaled)\n",
    "pred_species = [iris.target_names[i] for i in predictions]\n",
    "print(pred_species)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "a8acc2c1",
   "metadata": {},
   "source": [
    "### Step 8: Test New Samples\n",
    "We predict the species of new flowers using our trained model.\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1f925575",
   "metadata": {},
   "source": [
    "### Step 8: Test New Samples\n",
    "We test our trained model on new flower measurements to check if it predicts the correct species.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a8ff6081",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Predict species for new flowers\n",
    "new_samples = [\n",
    "    [5.1, 3.5, 1.4, 0.2],   # Likely Setosa\n",
    "    [6.2, 2.9, 4.3, 1.3],   # Likely Versicolor\n",
    "    [6.5, 3.0, 5.8, 2.2]    # Likely Virginica\n",
    "]\n",
    "\n",
    "# Scale features\n",
    "new_samples_scaled = scaler.transform(new_samples)\n",
    "\n",
    "# Predict species\n",
    "predictions = model.predict(new_samples_scaled)\n",
    "\n",
    "# Convert numeric labels to species names\n",
    "pred_species = [iris.target_names[i] for i in predictions]\n",
    "print(pred_species)\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
