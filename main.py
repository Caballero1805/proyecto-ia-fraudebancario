"""
PROYECTO FINAL: Sistema de Detección de Fraude en Tarjetas de Crédito
Archivo principal que orquesta todo el pipeline.
"""

import os
import pandas as pd
from src.data_loader import CreditCardDataLoader
from src.preprocessing import FraudPreprocessor
from src.models import crear_modelos, entrenar_todos
from src.evaluation import (
    evaluar_todos, graficar_matriz_confusion, 
    graficar_curvas_roc, graficar_comparacion_metricas
)


def main():
    print("🚀 INICIANDO SISTEMA DE DETECCIÓN DE FRAUDE 🚀\n")
    
    # Rutas
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta_csv = os.path.join(base_dir, 'data', 'creditcard.csv')
    ruta_resultados = os.path.join(base_dir, 'results')
    ruta_graficas = os.path.join(ruta_resultados, 'graficas')
    
    os.makedirs(ruta_graficas, exist_ok=True)
    
    # 1. Cargar datos
    print("1️⃣ CARGA DE DATOS")
    loader = CreditCardDataLoader(ruta_csv)
    df = loader.cargar()
    loader.analisis_clases()
    
    # 2. Preprocesamiento
    print("\n2️⃣ PREPROCESAMIENTO")
    preprocessor = FraudPreprocessor(df, test_size=0.3, random_state=42)
    datos = preprocessor.preprocesar_completo()
    
    X_train = datos['X_train']
    y_train = datos['y_train']
    X_test = datos['X_test']
    y_test = datos['y_test']
    
    # 3. Crear y entrenar modelos
    print("\n3️⃣ ENTRENAMIENTO")
    modelos = crear_modelos(random_state=42)
    modelos_entrenados = entrenar_todos(modelos, X_train, y_train)
    
    # 4. Evaluación
    print("\n4️⃣ EVALUACIÓN")
    df_resultados, predicciones, probabilidades = evaluar_todos(
        modelos_entrenados, X_test, y_test
    )
    
    # 5. Guardar resultados en CSV
    print("\n5️⃣ GUARDANDO RESULTADOS")
    ruta_csv_resultados = os.path.join(ruta_resultados, 'metricas_modelos.csv')
    df_resultados.to_csv(ruta_csv_resultados, index=False)
    print(f"   ✅ Métricas guardadas en: {ruta_csv_resultados}")
    
    # 6. Generar gráficas
    print("\n6️⃣ GENERANDO GRÁFICAS")
    graficar_matriz_confusion(
        modelos_entrenados, X_test, y_test,
        os.path.join(ruta_graficas, 'matrices_confusion.png')
    )
    
    graficar_curvas_roc(
        modelos_entrenados, X_test, y_test,
        os.path.join(ruta_graficas, 'curvas_roc.png')
    )
    
    graficar_comparacion_metricas(
        df_resultados,
        os.path.join(ruta_graficas, 'comparacion_metricas.png')
    )
    
    # 7. Resumen final
    print("\n" + "="*60)
    print("📋 RESUMEN FINAL")
    print("="*60)
    print(df_resultados.to_string(index=False))
    
    # Identificar mejor modelo por F1-Score
    mejor_idx = df_resultados['F1-Score'].idxmax()
    mejor_modelo = df_resultados.loc[mejor_idx, 'Modelo']
    mejor_f1 = df_resultados.loc[mejor_idx, 'F1-Score']
    
    print(f"\n🏆 MEJOR MODELO (por F1-Score): {mejor_modelo}")
    print(f"   F1-Score: {mejor_f1:.4f}")
    
    print("\n🎉 ¡SISTEMA EJECUTADO EXITOSAMENTE!")
    print(f"📁 Revisa la carpeta: {ruta_resultados}")


if __name__ == "__main__":
    main()