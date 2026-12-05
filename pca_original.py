import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Cargar el conjunto de datos
datos = load_breast_cancer()

df = pd.DataFrame(datos.data, columns=datos.feature_names)

# Estandarizar los datos
escalador = StandardScaler()
datos_escalados = escalador.fit_transform(df)

# Aplicar PCA para reducir a 2 componentes
pca = PCA(n_components=2)
datos_reducidos = pca.fit_transform(datos_escalados)

# Crear un nuevo conjunto de datos
resultado = pd.DataFrame(
    datos_reducidos,
    columns=["Componente 1", "Componente 2"]
)

resultado["Diagnostico"] = datos.target

# Mostrar resultados
print("REDUCCION DE DIMENSIONALIDAD CON PCA")
print("Dimensiones originales:", datos.data.shape)
print("Dimensiones reducidas:", datos_reducidos.shape)

print("\nVarianza explicada:")
print(pca.explained_variance_ratio_)

print("\nPorcentaje de informacion conservada:",
      round(sum(pca.explained_variance_ratio_) * 100, 2), "%")

print("\nPrimeros datos reducidos:")
print(resultado.head())

# Graficar los resultados
plt.figure(figsize=(10, 7))

for grupo, nombre in enumerate(datos.target_names):
    seleccion = resultado["Diagnostico"] == grupo

    plt.scatter(
        resultado.loc[seleccion, "Componente 1"],
        resultado.loc[seleccion, "Componente 2"],
        label=nombre,
        s=45
    )

plt.title("Reduccion de dimensionalidad utilizando PCA")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.legend(title="Diagnostico")
plt.grid(True)
plt.tight_layout()

plt.savefig("resultado_PCA.png", dpi=200)
plt.show()
