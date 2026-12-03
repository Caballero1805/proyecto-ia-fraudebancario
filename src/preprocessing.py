"""
Módulo de preprocesamiento de datos.
Incluye: escalado, manejo de desbalanceo con SMOTE y división train/test.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


class FraudPreprocessor:
    """Preprocesa el dataset de fraude de tarjetas de crédito."""

    def __init__(self, df, test_size=0.3, random_state=42):
        """
        Args:
            df: DataFrame con los datos
            test_size: Proporción para el conjunto de prueba
            random_state: Semilla para reproducibilidad
        """
        self.df = df.copy()
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def separar_variables(self):
        """Separa características (X) y variable objetivo (y)."""
        # 'Class' es la variable objetivo (0=legítimo, 1=fraude)
        # 'Time' y 'Amount' también se incluyen como características
        self.X = self.df.drop('Class', axis=1)
        self.y = self.df['Class']
        print(f"✅ Variables separadas:")
        print(f"   Características (X): {self.X.shape}")
        print(f"   Objetivo (y): {self.y.shape}")
        print(f"   Clases en y: {dict(self.y.value_counts())}")
        return self.X, self.y

    def dividir_train_test(self):
        """Divide los datos en entrenamiento y prueba ANTES de aplicar SMOTE."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=self.y  # Mantiene la proporción de clases en ambos conjuntos
        )
        print(f"\n✅ División train/test completada:")
        print(f"   Train: {self.X_train.shape[0]} muestras ({self.y_train.sum()} fraudes)")
        print(f"   Test:  {self.X_test.shape[0]} muestras ({self.y_test.sum()} fraudes)")
        return self.X_train, self.X_test, self.y_train, self.y_test

    def escalar_datos(self):
        """Escala las características usando StandardScaler."""
        # Ajustar solo en train para evitar data leakage
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print(f"\n✅ Datos escalados con StandardScaler")
        return self.X_train_scaled, self.X_test_scaled

    def aplicar_smote(self):
        """
        Aplica SMOTE solo al conjunto de entrenamiento para balancear clases.
        SMOTE genera ejemplos sintéticos de la clase minoritaria (fraude).
        """
        print(f"\n⚠️  Aplicando SMOTE al conjunto de entrenamiento...")
        print(f"   Antes de SMOTE: {dict(pd.Series(self.y_train).value_counts())}")
        
        smote = SMOTE(random_state=self.random_state, k_neighbors=5)
        self.X_train_resampled, self.y_train_resampled = smote.fit_resample(
            self.X_train_scaled, self.y_train
        )
        
        print(f"   Después de SMOTE: {dict(pd.Series(self.y_train_resampled).value_counts())}")
        print(f"   ✅ SMOTE aplicado. Datos balanceados para entrenamiento.")
        return self.X_train_resampled, self.y_train_resampled

    def preprocesar_completo(self):
        """Ejecuta todo el pipeline de preprocesamiento."""
        print("\n" + "="*60)
        print("PIPELINE DE PREPROCESAMIENTO")
        print("="*60)
        
        self.separar_variables()
        self.dividir_train_test()
        self.escalar_datos()
        self.aplicar_smote()
        
        return {
            'X_train': self.X_train_resampled,
            'y_train': self.y_train_resampled,
            'X_test': self.X_test_scaled,
            'y_test': self.y_test
        }


# Bloque de prueba
if __name__ == "__main__":
    import os
    ruta = os.path.join('data', 'creditcard.csv')
    df = pd.read_csv(ruta)
    
    preprocessor = FraudPreprocessor(df)
    datos = preprocessor.preprocesar_completo()
    
    print(f"\n📊 Resumen final:")
    print(f"   X_train: {datos['X_train'].shape}")
    print(f"   y_train: {datos['y_train'].shape}")
    print(f"   X_test:  {datos['X_test'].shape}")
    print(f"   y_test:  {datos['y_test'].shape}")