import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from scipy.spatial.distance import pdist
from scipy.stats import pearsonr

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Cargar el conjunto de datos
datos = load_breast_cancer()

df = pd.DataFrame(
    datos.data,
    columns=datos.feature_names
)

print("METRICAS DE REDUCCION DE DIMENSIONALIDAD CON PCA")
print("Dimensiones originales:", datos.data.shape)

# Estandarizar los datos
escalador = StandardScaler()
datos_escalados = escalador.fit_transform(df)

# Calcular las distancias originales
distancias_originales = pdist(
    datos_escalados,
    metric="euclidean"
)

# Aplicar PCA con diferentes cantidades de componentes
componentes = [2, 3, 5, 10, 15, 20, 30]
resultados = []

for n in componentes:

    pca = PCA(n_components=n)
    datos_reducidos = pca.fit_transform(datos_escalados)

    # 1. Varianza preservada
    varianza_preservada = (
        np.sum(pca.explained_variance_ratio_) * 100
    )

    # 2. Preservación de distancias
    distancias_reducidas = pdist(
        datos_reducidos,
        metric="euclidean"
    )

    correlacion_distancias = pearsonr(
        distancias_originales,
        distancias_reducidas
    )[0]

    # 3. Error de reconstrucción
    datos_reconstruidos = pca.inverse_transform(
        datos_reducidos
    )

    error_reconstruccion = np.mean(
        (datos_escalados - datos_reconstruidos) ** 2
    )

    resultados.append({
        "Componentes": n,
        "Varianza preservada (%)": round(
            varianza_preservada, 2
        ),
        "Preservacion de distancias": round(
            correlacion_distancias, 4
        ),
        "Error de reconstruccion (MSE)": round(
            error_reconstruccion, 6
        )
    })

# Mostrar tabla comparativa
tabla = pd.DataFrame(resultados)

print("\nTABLA COMPARATIVA DE METRICAS")
print(tabla.to_string(index=False))

# Guardar tabla
tabla.to_csv(
    "tabla_metricas_PCA.csv",
    index=False,
    encoding="utf-8-sig"
)

# Grafica 1: Varianza preservada
plt.figure(figsize=(8, 5))
plt.plot(
    tabla["Componentes"],
    tabla["Varianza preservada (%)"],
    marker="o"
)
plt.title("PCA: Varianza preservada")
plt.xlabel("Numero de componentes principales")
plt.ylabel("Varianza preservada (%)")
plt.xticks(componentes)
plt.grid(True)
plt.tight_layout()
plt.savefig("grafica_varianza_preservada.png", dpi=200)
plt.show()

# Grafica 2: Preservacion de distancias
plt.figure(figsize=(8, 5))
plt.plot(
    tabla["Componentes"],
    tabla["Preservacion de distancias"],
    marker="o"
)
plt.title("PCA: Preservacion de distancias")
plt.xlabel("Numero de componentes principales")
plt.ylabel("Correlacion de distancias")
plt.xticks(componentes)
plt.grid(True)
plt.tight_layout()
plt.savefig("grafica_preservacion_distancias.png", dpi=200)
plt.show()

# Grafica 3: Error de reconstruccion
plt.figure(figsize=(8, 5))
plt.plot(
    tabla["Componentes"],
    tabla["Error de reconstruccion (MSE)"],
    marker="o"
)
plt.title("PCA: Error de reconstruccion")
plt.xlabel("Numero de componentes principales")
plt.ylabel("Error cuadratico medio (MSE)")
plt.xticks(componentes)
plt.grid(True)
plt.tight_layout()
plt.savefig("grafica_error_reconstruccion.png", dpi=200)
plt.show()

print("\nSe guardaron la tabla y las tres graficas.")
