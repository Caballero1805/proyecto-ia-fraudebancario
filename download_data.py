"""
Descarga del dataset Credit Card Fraud Detection.
Fuente: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Versión pública disponible en repositorios abiertos.
"""

import os
import urllib.request
import pandas as pd

# URL pública del dataset (versión reducida para demo, o completa)
# Usamos la versión completa disponible en GitHub de jbrownlee
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv"

print("📥 Descargando dataset Credit Card Fraud Detection...")
print("⚠️  Nota: Este es un dataset anonimizado por PCA para proteger privacidad.\n")

try:
    os.makedirs('data', exist_ok=True)
    
    # Descargar
    urllib.request.urlretrieve(url, 'data/creditcard.csv')
    
    # Cargar y mostrar información
    df = pd.read_csv('data/creditcard.csv')
    
    print(f"✅ Dataset descargado exitosamente")
    print(f"📊 Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"\n📋 Primeras 5 filas:")
    print(df.head())
    print(f"\n📈 Distribución de clases (Target):")
    print(df['Class'].value_counts())
    print(f"\n⚠️  Porcentaje de fraude: {df['Class'].mean()*100:.3f}%")
    print(f"\n🔍 Columnas disponibles:")
    print(list(df.columns))
    
except Exception as e:
    print(f"❌ Error al descargar: {e}")
    print("\n📌 Descarga manual desde:")
    print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")