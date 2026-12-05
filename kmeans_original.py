import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Datos de ejemplo: edad e ingreso mensual de 15 clientes
datos = {
    "Edad": [19, 22, 25, 28, 31, 35, 38, 42, 45, 48, 52, 55, 58, 62, 65],
    "Ingreso": [
        9000, 11000, 13000, 15000, 18000,
        22000, 26000, 30000, 34000, 38000,
        42000, 46000, 50000, 55000, 60000
    ]
}

df = pd.DataFrame(datos)

# Preparar y estandarizar los datos
escalador = StandardScaler()
datos_escalados = escalador.fit_transform(
    df[["Edad", "Ingreso"]]
)

# Crear el modelo K-Means con 3 grupos
modelo = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Grupo"] = modelo.fit_predict(datos_escalados)

# Obtener los centroides
centroides = escalador.inverse_transform(
    modelo.cluster_centers_
)

# Mostrar los resultados
print("DATOS DE CLIENTES Y GRUPO ASIGNADO")
print(df.to_string(index=False))

print("\nCENTROIDES:")

for i, centroide in enumerate(centroides):
    print(
        f"Grupo {i}: Edad = {centroide[0]:.1f}, "
        f"Ingreso = ${centroide[1]:,.0f}"
    )

# Graficar los grupos
plt.figure(figsize=(9, 6))

for grupo in sorted(df["Grupo"].unique()):
    subconjunto = df[df["Grupo"] == grupo]

    plt.scatter(
        subconjunto["Edad"],
        subconjunto["Ingreso"],
        label=f"Grupo {grupo}",
        s=75
    )

# Mostrar los centroides
plt.scatter(
    centroides[:, 0],
    centroides[:, 1],
    marker="X",
    s=220,
    label="Centroides"
)

plt.title("Segmentación de clientes mediante K-Means")
plt.xlabel("Edad")
plt.ylabel("Ingreso mensual")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
