"""
Módulo de evaluación de modelos.
Calcula métricas y genera visualizaciones.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import os


def calcular_metricas(modelo, X_test, y_test, nombre):
    """
    Calcula todas las métricas relevantes para un modelo.
    
    Returns:
        dict: Diccionario con las métricas
    """
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]  # Probabilidad de clase positiva
    
    metricas = {
        'Modelo': nombre,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob)
    }
    
    return metricas, y_pred, y_prob


def evaluar_todos(modelos_entrenados, X_test, y_test):
    """Evalúa todos los modelos y retorna resultados."""
    print("\n" + "="*60)
    print("EVALUACIÓN DE MODELOS")
    print("="*60)
    
    resultados = []
    predicciones = {}
    probabilidades = {}
    
    for nombre, modelo in modelos_entrenados.items():
        metricas, y_pred, y_prob = calcular_metricas(modelo, X_test, y_test, nombre)
        resultados.append(metricas)
        predicciones[nombre] = y_pred
        probabilidades[nombre] = y_prob
        
        print(f"\n📊 {nombre}:")
        print(f"   Accuracy:  {metricas['Accuracy']:.4f}")
        print(f"   Precision: {metricas['Precision']:.4f}")
        print(f"   Recall:    {metricas['Recall']:.4f}")
        print(f"   F1-Score:  {metricas['F1-Score']:.4f}")
        print(f"   ROC-AUC:   {metricas['ROC-AUC']:.4f}")
    
    df_resultados = pd.DataFrame(resultados)
    return df_resultados, predicciones, probabilidades


def graficar_matriz_confusion(modelos_entrenados, X_test, y_test, ruta_guardado=None):
    """Genera matrices de confusión para todos los modelos."""
    n_modelos = len(modelos_entrenados)
    fig, axes = plt.subplots(1, n_modelos, figsize=(6*n_modelos, 5))
    
    if n_modelos == 1:
        axes = [axes]
    
    for ax, (nombre, modelo) in zip(axes, modelos_entrenados.items()):
        y_pred = modelo.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Legítimo', 'Fraude'],
                   yticklabels=['Legítimo', 'Fraude'])
        ax.set_title(f'{nombre}\nMatriz de Confusión')
        ax.set_xlabel('Predicción')
        ax.set_ylabel('Real')
    
    plt.tight_layout()
    
    if ruta_guardado:
        plt.savefig(ruta_guardado, dpi=300)
        print(f"📊 Matrices de confusión guardadas en: {ruta_guardado}")
    
    plt.show()


def graficar_curvas_roc(modelos_entrenados, X_test, y_test, ruta_guardado=None):
    """Genera curvas ROC comparativas."""
    plt.figure(figsize=(10, 7))
    
    for nombre, modelo in modelos_entrenados.items():
        y_prob = modelo.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'{nombre} (AUC = {auc:.4f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)', linewidth=1)
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
    plt.title('Curvas ROC Comparativas')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    
    if ruta_guardado:
        plt.savefig(ruta_guardado, dpi=300)
        print(f"📊 Curvas ROC guardadas en: {ruta_guardado}")
    
    plt.show()


def graficar_comparacion_metricas(df_resultados, ruta_guardado=None):
    """Genera gráfica de barras comparando métricas."""
    metricas_plot = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    x = np.arange(len(metricas_plot))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, (_, row) in enumerate(df_resultados.iterrows()):
        valores = [row[m] for m in metricas_plot]
        ax.bar(x + i*width, valores, width, label=row['Modelo'])
    
    ax.set_xlabel('Métrica')
    ax.set_ylabel('Valor')
    ax.set_title('Comparación de Métricas por Modelo')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metricas_plot)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if ruta_guardado:
        plt.savefig(ruta_guardado, dpi=300)
        print(f"📊 Comparación de métricas guardada en: {ruta_guardado}")
    
    plt.show()


# Bloque de prueba
if __name__ == "__main__":
    print("Módulo de evaluación cargado correctamente.")