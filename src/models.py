"""
Módulo de modelos de Machine Learning.
Implementa: Regresión Logística, Random Forest y XGBoost.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def crear_modelos(random_state=42):
    """
    Crea los 3 modelos con sus hiperparámetros.
    
    Returns:
        dict: Diccionario con los modelos inicializados
    """
    modelos = {
        'Regresión Logística': LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            C=0.01,  # Regularización fuerte para evitar overfitting
            class_weight='balanced'  # Manejo interno del desbalanceo
        ),
        'Random Forest': RandomForestClassifier(
            random_state=random_state,
            n_estimators=100,  # Número de árboles
            max_depth=10,  # Profundidad máxima para evitar overfitting
            min_samples_split=10,
            class_weight='balanced'
        ),
        'XGBoost': XGBClassifier(
            random_state=random_state,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=1,  # Ya balanceamos con SMOTE
            use_label_encoder=False,
            eval_metric='logloss'
        )
    }
    return modelos


def entrenar_modelo(modelo, X_train, y_train, nombre):
    """Entrena un modelo individual."""
    print(f"\n🔧 Entrenando {nombre}...")
    modelo.fit(X_train, y_train)
    print(f"   ✅ {nombre} entrenado correctamente")
    return modelo


def entrenar_todos(modelos, X_train, y_train):
    """Entrena todos los modelos y los retorna entrenados."""
    print("\n" + "="*60)
    print("ENTRENAMIENTO DE MODELOS")
    print("="*60)
    
    modelos_entrenados = {}
    for nombre, modelo in modelos.items():
        modelo_entrenado = entrenar_modelo(modelo, X_train, y_train, nombre)
        modelos_entrenados[nombre] = modelo_entrenado
    
    return modelos_entrenados


# Bloque de prueba
if __name__ == "__main__":
    print("Módulo de modelos cargado correctamente.")
    print("Modelos disponibles:")
    modelos = crear_modelos()
    for nombre in modelos.keys():
        print(f"   - {nombre}")