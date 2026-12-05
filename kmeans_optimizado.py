import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Datos de ejemplo: edad e ingreso mensual de 15 clientes
datos = {
    "Edad": [19, 22, 25, 28, 31, 35, 38, 42, 45, 48, 52, 55, 58, 62, 65],
    "Ingreso": [9000, 11000, 13000, 15000, 18000, 22000, 26000, 30000,
                34000, 38000, 42000, 46000, 50000, 55000, 60000]
}

df = pd.DataFrame(datos)

# Estandarizar los datos
escalador = StandardScaler()
datos_escalados = escalador.fit_transform(df[["Edad", "Ingreso"]])

# Probar diferentes cantidades de grupos
resultados = []

for k in range(2, 7):
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas = modelo.fit_predict(datos_escalados)

    silhouette = silhouette_score(datos_escalados, etiquetas)
    inercia = modelo.inertia_
    davies = davies_bouldin_score(datos_escalados, etiquetas)

    resultados.append({
        "K": k,
        "Silhouette": round(silhouette, 4),
        "Inercia": round(inercia, 4),
        "Davies-Bouldin": round(davies, 4)
    })

# Mostrar tabla comparativa
tabla = pd.DataFrame(resultados)

print("EVALUACION DEL ALGORITMO K-MEANS")
print("\nComparacion de metricas:")
print(tabla.to_string(index=False))

# Seleccionar el modelo con K=3
modelo_final = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Grupo"] = modelo_final.fit_predict(datos_escalados)

# Obtener centroides
centroides = escalador.inverse_transform(modelo_final.cluster_centers_)

print("\nAGRUPACION FINAL CON K=3")
print(df.to_string(index=False))

print("\nCENTROIDES:")
for i, centroide in enumerate(centroides):
    print(f"Grupo {i}: Edad = {centroide[0]:.1f}, Ingreso = ${centroide[1]:,.0f}")

# Grafica de Silhouette
plt.figure(figsize=(8, 5))
plt.plot(tabla["K"], tabla["Silhouette"], marker="o")
plt.title("Evaluacion K-Means: Silhouette")
plt.xlabel("Numero de grupos (K)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 7))
plt.grid(True)
plt.tight_layout()
plt.show()

# Grafica de Inercia
plt.figure(figsize=(8, 5))
plt.plot(tabla["K"], tabla["Inercia"], marker="o")
plt.title("Evaluacion K-Means: Inercia")
plt.xlabel("Numero de grupos (K)")
plt.ylabel("Inercia")
plt.xticks(range(2, 7))
plt.grid(True)
plt.tight_layout()
plt.show()

# Grafica de Davies-Bouldin
plt.figure(figsize=(8, 5))
plt.plot(tabla["K"], tabla["Davies-Bouldin"], marker="o")
plt.title("Evaluacion K-Means: Davies-Bouldin")
plt.xlabel("Numero de grupos (K)")
plt.ylabel("Davies-Bouldin")
plt.xticks(range(2, 7))
plt.grid(True)
plt.tight_layout()
plt.show()

# Grafica final de agrupacion
plt.figure(figsize=(9, 6))

for grupo in sorted(df["Grupo"].unique()):
    subconjunto = df[df["Grupo"] == grupo]
    plt.scatter(
        subconjunto["Edad"],
        subconjunto["Ingreso"],
        label=f"Grupo {grupo}",
        s=75
    )

plt.scatter(
    centroides[:, 0],
    centroides[:, 1],
    marker="X",
    s=220,
    label="Centroides"
)

plt.title("Segmentacion final de clientes con K-Means (K=3)")
plt.xlabel("Edad")
plt.ylabel("Ingreso mensual")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
