import os
import dill
import pandas as pd

PROJECT_PATH = os.environ.get('PROJECT_PATH')
if not PROJECT_PATH:
    # Если переменная окружения PROJECT_PATH не установлена, используем директорию на уровень выше текущей
    current_dir = os.path.dirname(os.path.abspath(__file__))
    PROJECT_PATH = os.path.abspath(os.path.join(current_dir, '..'))

MODEL_PATH = f'{PROJECT_PATH}/data/models/cars_pipe.pkl'
TEST_DIR = f'{PROJECT_PATH}/data/test'
PREDICTIONS_PATH = f'{PROJECT_PATH}/data/predictions/predictions.csv'


def load_model(model_path=MODEL_PATH):
    with open(model_path, "rb") as f:
        return dill.load(f)

def load_test_data(test_dir=TEST_DIR):
    dataframes = []
    for file in os.listdir(test_dir):
        if file.endswith(".json"):
            path = os.path.join(test_dir, file)
            with open(path, "r", encoding="utf-8") as f:
                record = pd.read_json(f, typ="series").to_frame().T
            dataframes.append(record)
    return dataframes


def make_predictions(model, test_data):
    predictions = []
    for df in test_data:
        preds = model.predict(df)
        predictions.append({'car_id': df['id'].iloc[0], 'prediction': preds})
    df_predictions = pd.DataFrame(predictions)
    return df_predictions

def save_predictions(preds, path=PREDICTIONS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    preds.to_csv(path, index=False)

def predict():
    model = load_model()
    test_data = load_test_data()
    preds = make_predictions(model, test_data)
    save_predictions(preds)


if __name__ == '__main__':
    predict()
