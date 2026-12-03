"""
Pruebas unitarias del Sistema de Detección de Fraude.
Valida: Carga de datos, Preprocesamiento (SMOTE), Modelos y Evaluación.

Ejecutar desde la raíz del proyecto (proyecto_final_fraude):
    python -m unittest discover tests
"""

import unittest
import os
import sys
import pandas as pd
import numpy as np

# Asegurar que la raíz del proyecto esté en el path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import CreditCardDataLoader
from src.preprocessing import FraudPreprocessor
from src.models import crear_modelos, entrenar_modelo
from src.evaluation import calcular_metricas


class TestDataLoader(unittest.TestCase):
    """Pruebas para la carga y validación del dataset."""

    @classmethod
    def setUpClass(cls):
        """Cargar el dataset real una sola vez."""
        cls.ruta_csv = os.path.join(project_root, 'data', 'creditcard.csv')
        # Si no existe el archivo, saltamos las pruebas de carga
        if not os.path.exists(cls.ruta_csv):
            raise FileNotFoundError("No se encontró data/creditcard.csv. Ejecuta download_data.py primero.")

    def test_cargar_datos_dimensiones(self):
        """Caso representativo: El dataset debe tener 284,807 filas y 31 columnas."""
        loader = CreditCardDataLoader(self.ruta_csv)
        df = loader.cargar()
        self.assertEqual(df.shape, (284807, 31))

    def test_columnas_esenciales(self):
        """Verifica que existan las columnas críticas."""
        loader = CreditCardDataLoader(self.ruta_csv)
        df = loader.cargar()
        columnas_requeridas = ['Time', 'Amount', 'Class', 'V1', 'V28']
        for col in columnas_requeridas:
            self.assertIn(col, df.columns, f"Falta la columna {col}")

    def test_sin_valores_nulos(self):
        """Caso límite: El dataset original no debe tener valores nulos."""
        loader = CreditCardDataLoader(self.ruta_csv)
        df = loader.cargar()
        total_nulos = df.isnull().sum().sum()
        self.assertEqual(total_nulos, 0, "El dataset tiene valores nulos inesperados")


class TestPreprocessing(unittest.TestCase):
    """Pruebas para el preprocesamiento y SMOTE."""

    def test_smote_balancea_clases(self):
        """
        Caso representativo: SMOTE debe igualar la cantidad de clases minoritarias y mayoritarias.
        Usamos un dataset sintético pequeño para que la prueba sea rápida.
        """
        # Crear datos sintéticos desbalanceados (900 clase 0, 100 clase 1)
        np.random.seed(42)
        df_dummy = pd.DataFrame({
            'V1': np.random.randn(1000),
            'V2': np.random.randn(1000),
            'Amount': np.random.rand(1000) * 100,
            'Class': [0]*900 + [1]*100
        })
        
        preprocessor = FraudPreprocessor(df_dummy, test_size=0.2, random_state=42)
        datos = preprocessor.preprocesar_completo()
        
        y_train = datos['y_train']
        conteo_clases = pd.Series(y_train).value_counts()
        
        # SMOTE debe hacer que ambas clases tengan la misma cantidad
        self.assertEqual(conteo_clases[0], conteo_clases[1], "SMOTE no balanceó las clases correctamente")

    def test_division_train_test(self):
        """Verifica que la división sea aproximadamente 70% train y 30% test."""
        df_dummy = pd.DataFrame({
            'V1': np.random.randn(1000),
            'Class': [0]*500 + [1]*500
        })
        preprocessor = FraudPreprocessor(df_dummy, test_size=0.3, random_state=42)
        preprocessor.separar_variables()
        preprocessor.dividir_train_test()
        
        total = len(preprocessor.X)
        self.assertAlmostEqual(len(preprocessor.X_train) / total, 0.7, places=1)
        self.assertAlmostEqual(len(preprocessor.X_test) / total, 0.3, places=1)


class TestModels(unittest.TestCase):
    """Pruebas para la creación y entrenamiento de modelos."""

    def test_crear_tres_modelos(self):
        """Debe crear exactamente 3 modelos: Regresión Logística, Random Forest, XGBoost."""
        modelos = crear_modelos()
        self.assertEqual(len(modelos), 3)
        self.assertIn('Regresión Logística', modelos)
        self.assertIn('Random Forest', modelos)
        self.assertIn('XGBoost', modelos)

    def test_entrenar_modelo_sin_errores(self):
        """Caso representativo: Entrenar un modelo con datos dummy no debe lanzar excepciones."""
        df_dummy = pd.DataFrame({
            'V1': np.random.randn(100),
            'Class': [0]*80 + [1]*20
        })
        prep = FraudPreprocessor(df_dummy, test_size=0.2)
        datos = prep.preprocesar_completo()
        
        modelos = crear_modelos()
        # Probamos solo con Regresión Logística por velocidad
        modelo_lr = modelos['Regresión Logística']
        modelo_entrenado = entrenar_modelo(modelo_lr, datos['X_train'], datos['y_train'], 'LR Test')
        
        # Verificar que el modelo ya fue ajustado (tiene el atributo coef_)
        self.assertTrue(hasattr(modelo_entrenado, 'coef_'))


class TestEvaluation(unittest.TestCase):
    """Pruebas para las métricas de evaluación."""

    def test_metricas_en_rango_valido(self):
        """
        Caso límite: Todas las métricas (Accuracy, Precision, Recall, F1, AUC) 
        deben estar entre 0.0 y 1.0.
        """
        # Datos dummy perfectos para asegurar métricas válidas
        X_test = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y_test = np.array([0, 1, 0, 1])
        
        # Creamos un modelo dummy que predice perfecto
        from sklearn.linear_model import LogisticRegression
        modelo_dummy = LogisticRegression().fit(X_test, y_test)
        
        metricas, _, _ = calcular_metricas(modelo_dummy, X_test, y_test, 'Dummy')
        
        for key, value in metricas.items():
            if key != 'Modelo':
                self.assertGreaterEqual(value, 0.0, f"{key} es menor a 0")
                self.assertLessEqual(value, 1.0, f"{key} es mayor a 1")


if __name__ == "__main__":
    unittest.main()