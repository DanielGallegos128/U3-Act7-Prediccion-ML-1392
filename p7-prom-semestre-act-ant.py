
# =====================================================
# EJEMPLO 2: Predicción de PROMEDIO DEL SEMESTRE
# a partir del PROMEDIO DEL SEMESTRE ANTERIOR
# Aprendizaje Supervisado - Regresión Lineal
# ALUMNO: Daniel Gallegos NC 1392
# =====================================================

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (30 estudiantes)
np.random.seed(7)

# Promedios del semestre anterior (0 a 10)
promedio_anterior = np.random.uniform(6, 10, 30)

# Promedios del semestre actual + ruido
promedio_actual = (
    1 + 0.85 * promedio_anterior
    + np.random.normal(0, 0.5, 30)
)

# Limitar los promedios entre 0 y 10
promedio_actual = np.clip(promedio_actual, 0, 10)

datos = pd.DataFrame({
    'Promedio_Semestre_Anterior': promedio_anterior,
    'Promedio_Semestre_Actual': promedio_actual
})

print("📊 Primeros 5 estudiantes:")
print(datos.head())

# 3. SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Promedio_Semestre_Anterior']]
y = datos['Promedio_Semestre_Actual']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. PREDECIR
predicciones = modelo.predict(X_test)

# 6. EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")

print(
    f"📐 Fórmula: Promedio actual = "
    f"{modelo.intercept_:.2f} + "
    f"{modelo.coef_[0]:.3f} * Promedio anterior"
)

# 7. PREDECIR EL PROMEDIO DEL SIGUIENTE SEMESTRE
promedio_nuevo = np.array([[8.5]])

prediccion_nueva = modelo.predict(promedio_nuevo)

print("\n🔮 Predicción del siguiente semestre:")
print(
    f"Promedio anterior: {promedio_nuevo[0][0]:.2f}"
)
print(
    f"Promedio estimado: "
    f"{np.clip(prediccion_nueva[0], 0, 10):.2f}"
)

# 8. VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos de entrenamiento
sns.scatterplot(
    x=X_train['Promedio_Semestre_Anterior'],
    y=y_train,
    color='dodgerblue',
    s=80,
    label='Entrenamiento'
)

# Datos de prueba
sns.scatterplot(
    x=X_test['Promedio_Semestre_Anterior'],
    y=y_test,
    color='crimson',
    s=100,
    marker='X',
    label='Prueba'
)

# Línea de tendencia
x_linea = np.linspace(0, 10, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Modelo de regresión'
)

# Predicción del nuevo promedio
plt.scatter(
    promedio_nuevo,
    prediccion_nueva,
    color='purple',
    s=150,
    marker='*',
    label='Predicción'
)

plt.title(
    'Predicción del Promedio del Semestre',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Promedio del Semestre Anterior')
plt.ylabel('Promedio del Semestre Actual')

plt.xlim(0, 10)
plt.ylim(0, 10)

plt.legend()
plt.tight_layout()
plt.show()
# ALUMNO: Daniel Gallegos NC 1392
