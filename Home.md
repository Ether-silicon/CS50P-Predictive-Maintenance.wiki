Welcome to the CS50P-Predictive-Maintenance wiki!

Here's a draft for a GitHub Wiki page to explain the provided Python code for predictive maintenance using a Decision Tree classifier:

---

## Predictive Maintenance with Decision Tree Classifier

### Overview
This project aims to enhance equipment efficiency by predicting machine failures using a Decision Tree classifier. The code follows the CRISP-DM framework, which includes phases such as data understanding, data preparation, modeling, evaluation, and deployment.

### Table of Contents
1. Introduction
2. Data Loading
3. Data Preprocessing
4. Model Training
5. Model Evaluation
6. Generating Predictions
7. Confusion Matrix Heatmap
8. Conclusion

### Introduction
This project uses a Decision Tree classifier to predict the type of machine failure. The dataset includes various features such as sensor readings and maintenance records. The goal is to reduce unplanned downtime and optimize maintenance schedules.

### Data Loading
The `load_data` function loads the dataset from a CSV file. It checks for the presence of the file and handles missing values.

```python
def load_data(data_path):
    if data_path.endswith(".csv"):
        try:
            data = pd.read_csv(data_path)
        except FileNotFoundError:
            print(f"Data file not found at path: {data_path}")
            return None
    else:
        print("Not valid data file")
        return None

    if data.isnull().values.any():
        print("This file contains missing values.")
    return data
```

### Data Preprocessing
The `data_preprocessing` function handles missing values, formats data, and drops unnecessary columns.

```python
def data_preprocessing(data):
    if data.isnull().values.any():
        print("This dataset contains null value")
        data = handle_missingdata(data)
    data = data_formatting(data)
    data = clean_ProductID(data)
    data = drop_column(data)
    return data

def handle_missingdata(data, strategy="mean"):
    if strategy == "mean":
        data = data.fillna(data.mean())
    return data

def data_formatting(data):
    data['Tool wear [min]'] = data['Tool wear [min]'].astype('float64')
    data['Rotational speed [rpm]'] = data['Rotational speed [rpm]'].astype('float64')
    data.rename(columns={
        'Air temperature [K]': 'Air temperature',
        'Process temperature [K]': 'Process temperature',
        'Rotational speed [rpm]': 'Rotational speed',
        'Torque [Nm]': 'Torque',
        'Tool wear [min]': 'Tool wear'
    }, inplace=True)
    return data

def clean_ProductID(data):
    data['Product ID'] = data['Product ID'].apply(lambda x: x[1:]).astype(int)
    return data

def drop_column(data):
    data = data[data['Failure Type'] != 'Random Failures']
    data = data[~((data['Target'] == 1) & (data['Failure Type'] == 'No Failure'))]
    data.reset_index(drop=True, inplace=True)
    return data
```

### Model Training
The `train_model` function trains a Decision Tree classifier on the training data.

```python
def train_model(X_train, y_train):
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    return model
```

### Model Evaluation
The model is evaluated using accuracy, F1 score, and a confusion matrix.

```python
def main():
    file_path = "predictive_maintenance.csv"
    data = load_data(file_path)

    if data is not None:
        data = data_preprocessing(data)
        target_variable = "Failure Type"
        X = data.drop([target_variable, "UDI", "Product ID", "Type"], axis=1)
        y = data[target_variable]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

        model = train_model(X_train, y_train)
        predictions = make_prediction(model, X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="weighted")
        cm = confusion_matrix(y_test, predictions)

        print("Accuracy:", accuracy)
        print("F1-score:", f1)
        print("Confusion Matrix:\n", cm)
```

### Generating Predictions
The `make_prediction` function generates predictions using the trained model.

```python
def make_prediction(model, data):
    return model.predict(data)
```

### Confusion Matrix Heatmap
A heatmap of the confusion matrix is generated to visualize the model's performance.

```python
def main():
    # ... (previous code)

    # Generate heatmap for confusion matrix
    classes = ["0", "1", "2", "3", "4"]
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    plt.figure(figsize=(10,7))
    cm_plot = sn.heatmap(df_cm, annot=True)
    cm_plot.figure.savefig("cm.png")
    plt.show()
```

### Conclusion
This project demonstrates the use of a Decision Tree classifier for predictive maintenance. By predicting the type of machine failure, we can reduce downtime and optimize maintenance schedules, ultimately enhancing equipment efficiency.

---

Feel free to customize this Wiki page further to fit your project's specific details and requirements. If you need any more help, let me know!