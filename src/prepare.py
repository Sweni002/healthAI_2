import pandas as pd
from pathlib import Path

in_file = Path("data/raw/Diseases_and_Symptoms_dataset.csv")
out_file = Path("data/processed/Dataset_clean.csv")

def prepare_dataset():
    
    df = pd.read_csv(in_file)
    
    missing_values = df.isnull().sum().sum()
    print(f"Valeur manquante : {missing_values}")
    
    duplicates = df.duplicated().sum()
    print(f"Doublons :{duplicates}")
    
    if duplicates>0 :
        df = df.drop_duplicates()
    
    if "diseases" not in df.columns:
        raise ValueError("La maladie est adbsente")
    
    symptom_columns = [column for column in df.columns if column != "diseases"]
    
    for column in symptom_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    
    df[symptom_columns] = df[symptom_columns].fillna(0)
    df[symptom_columns]=df[symptom_columns].astype(int)
    
    # creation de dossier output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    # save
    df.to_csv(out_file, index=False)


if __name__ == "__main__":
    prepare_dataset()