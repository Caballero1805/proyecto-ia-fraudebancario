"""
Módulo de carga y análisis exploratorio de datos (EDA).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


class CreditCardDataLoader:
    """Carga y analiza el dataset de fraude de tarjetas de crédito."""

    def __init__(self, ruta_csv):
        self.ruta = ruta_csv
        self.df = None

    def cargar(self):
        """Carga el dataset desde CSV."""
        if not os.path.exists(self.ruta):
            raise FileNotFoundError(f"No se encontró: {self.ruta}")
        
        self.df = pd.read_csv(self.ruta)
        print(f"✅ Dataset cargado: {self.df.shape[0]} filas, {self.df.shape[1]} columnas")
        return self.df

    def informacion_general(self):
        """Muestra información general del dataset."""
        print("\n" + "="*60)
        print("INFORMACIÓN GENERAL DEL DATASET")
        print("="*60)
        print(f"\n📊 Dimensiones: {self.df.shape}")
        print(f"\n📋 Tipos de datos:")
        print(self.df.dtypes.value_counts())
        print(f"\n🔍 Valores nulos por columna:")
        print(self.df.isnull().sum().sum(), "valores nulos en total")
        print(f"\n📈 Estadísticas descriptivas:")
        print(self.df.describe())

    def analisis_clases(self):
        """Analiza la distribución de clases (legítimo vs fraude)."""
        print("\n" + "="*60)
        print("ANÁLISIS DE CLASES (TARGET)")
        print("="*60)
        
        total = len(self.df)
        fraudes = self.df['Class'].sum()
        legitimos = total - fraudes
        
        print(f"\n✅ Transacciones legítimas: {legitimos:,} ({legitimos/total*100:.2f}%)")
        print(f"❌ Transacciones fraudulentas: {int(fraudes):,} ({fraudes/total*100:.3f}%)")
        print(f"\n⚠️  Ratio de desbalanceo: {legitimos/fraudes:.1f}:1")
        print("   (Por cada fraude hay ~578 transacciones legítimas)")

    def graficar_distribucion(self, ruta_guardado=None):
        """Genera gráficas de distribución."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Distribución de clases
        clases = self.df['Class'].value_counts()
        axes[0].bar(['Legítimo (0)', 'Fraude (1)'], clases.values, 
                    color=['#2ecc71', '#e74c3c'])
        axes[0].set_title('Distribución de Clases')
        axes[0].set_ylabel('Cantidad')
        for i, v in enumerate(clases.values):
            axes[0].text(i, v + 1000, f'{v:,}', ha='center')
        
        # Distribución del monto
        axes[1].hist(self.df['Amount'], bins=50, color='#3498db', edgecolor='black')
        axes[1].set_title('Distribución del Monto de Transacción')
        axes[1].set_xlabel('Monto')
        axes[1].set_ylabel('Frecuencia')
        
        plt.tight_layout()
        
        if ruta_guardado:
            plt.savefig(ruta_guardado, dpi=300)
            print(f"📊 Gráfica guardada en: {ruta_guardado}")
        
        plt.show()

    def correlacion_con_fraude(self):
        """Analiza correlación de variables con el fraude."""
        print("\n" + "="*60)
        print("CORRELACIÓN CON LA VARIABLE OBJETIVO (Class)")
        print("="*60)
        
        correlaciones = self.df.corr()['Class'].drop('Class').sort_values(ascending=False)
        print("\nTop 5 variables más correlacionadas con fraude:")
        print(correlaciones.head())
        print("\nTop 5 variables menos correlacionadas:")
        print(correlaciones.tail())


# Bloque de prueba
if __name__ == "__main__":
    ruta = os.path.join('data', 'creditcard.csv')
    loader = CreditCardDataLoader(ruta)
    loader.cargar()
    loader.informacion_general()
    loader.analisis_clases()
    loader.correlacion_con_fraude()