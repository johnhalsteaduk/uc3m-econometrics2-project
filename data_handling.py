import pandas as pd

def load_project_data():
    df = pd.read_csv('data.csv', index_col=0, parse_dates=True)
    return df