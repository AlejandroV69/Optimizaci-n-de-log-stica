import pulp as pl
import numpy as np
from math import sqrt

# --- 1. DEFINICIÓN DE DATOS DEL PROBLEMA ---

# Coordenadas de los nodos (0 es el depósito)
# Nota: La distancia euclidiana se usará como costo (d_ij) y tiempo de viaje (t_ij)
COORDENADAS = {
    0: (0, 0),      # Depósito
    1: (5, 10),
    2: (20, 5),
    3: (10, 25),
    4: (30, 15),
    5: (15, 30),
    6: (25, 35)
}

# Demandas de los clientes (q_i)
DEMANDAS = {
    0: 0,
    1: 15,
    2: 25,
    3: 10,
    4: 30,
    5: 5,
    6: 20
}
# Suma total de la demanda: 105

# Tiempos de servicio en cada nodo (s_i) en minutos
TIEMPO_SERVICIO = {
    0: 0,
    1: 10,
    2: 15,
    3: 5,
    4: 20,
    5: 5,
    6: 10
}

# Ventanas de tiempo (minutos desde las 8:00 AM) [a_i, b_i]
# Depósito (8:00-18:00) = [0, 600]
# Cliente 1 (8:30-10:30) = [30, 150], etc.
VENTANAS_TIEMPO = {
    0: [0, 600],
    1: [30, 150],
    2: [60, 210],
    3: [120, 240],
    4: [240, 360],
    5: [360, 480],
    6: [420, 540]
}

# Parámetros de vehículos
VEHICULOS = [1, 2]
CAPACIDAD_VEHICULOS = {1: 60, 2: 60} # Q_k

# Constante grande para la restricción Big M (M)
# M debe ser mayor que el tiempo máximo de ruta (ej. 600 min + holgura)
BIG_M = 1000 

# --- 2. CÁLCULO DE MATRIZ DE DISTANCIA/TIEMPO ---

NODOS = list(COORDENADAS.keys())
CLIENTES = NODOS[1:]

def calcular_distancia(c1, c2):
    """Calcula la distancia euclidiana entre dos coordenadas."""
    return sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)

# d_ij: Costo/Distancia, t_ij: Tiempo de viaje (asumimos d_ij = t_ij)
distancia = {}
for i in NODOS:
    for j in NODOS:
        distancia[(i, j)] = calcular_distancia(COORDENADAS[i], COORDENADAS[j])

tiempo_viaje = distancia # t_ij = d_ij

# --- 3. MODELADO DE PROGRAMACIÓN LINEAL ENTERA (PLE) ---

# Crear el problema
prob = pl.LpProblem("VRP_TW_Logistica_Ultima_Milla", pl.LpMinimize)

# Definir Variables de Decisión X_ijk (Binaria)
X = pl.LpVariable.dicts("X", 
                        ((i, j, k) for i in NODOS for j in NODOS if i != j for k in VEHICULOS),
                        lowBound=0, upBound=1, cat=pl.LpBinary)

# Definir Variables de Decisión T_i (Continua)
# Tiempo de inicio de servicio en el nodo i
T = pl.LpVariable.dicts("T", NODOS, lowBound=0, cat=pl.LpContinuous)

# --- 4. FUNCIÓN OBJETIVO ---

# Minimizar la distancia total recorrida
prob += pl.lpSum(distancia[(i, j)] * X[(i, j, k)] 
                  for i in NODOS for j in NODOS if i != j 
                  for k in VEHICULOS), "Distancia_Total_Minima"

# --- 5. RESTRICCIONES ---

# A. Restricciones de Cobertura y Flujo
for i in CLIENTES:
    # R1: Cada cliente i debe ser visitado exactamente una vez
    prob += pl.lpSum(X[(i, j, k)] for j in NODOS if i != j for k in VEHICULOS) == 1, \
            f"R1_Cobertura_Cliente_{i}"

for j in CLIENTES:
    for k in VEHICULOS:
        # R2: Flujo: Si un vehículo k llega a j, debe salir de j
        prob += pl.lpSum(X[(i, j, k)] for i in NODOS if i != j) == \
                pl.lpSum(X[(j, l, k)] for l in NODOS if j != l), \
                f"R2_Flujo_Nodo_{j}_Vehiculo_{k}"

for k in VEHICULOS:
    # R3a: Cada vehículo k debe salir del depósito (o no usarse)
    prob += pl.lpSum(X[(0, j, k)] for j in CLIENTES) <= 1, \
            f"R3a_Salida_Depósito_V{k}"
    # R3b: Cada vehículo k que sale debe regresar al depósito
    prob += pl.lpSum(X[(i, 0, k)] for i in CLIENTES) == pl.lpSum(X[(0, j, k)] for j in CLIENTES), \
            f"R3b_Regreso_Depósito_V{k}"

# B. Restricciones de Capacidad
for k in VEHICULOS:
    # R4: La demanda total de los clientes visitados por el vehículo k no puede exceder Q_k
    prob += pl.lpSum(DEMANDAS[i] * X[(i, j, k)] for i in CLIENTES for j in NODOS if i != j) <= CAPACIDAD_VEHICULOS[k], \
            f"R4_Capacidad_V{k}"

# C. Restricciones de Tiempo
for i in NODOS:
    # R5: Ventanas de Tiempo (a_i <= T_i <= b_i)
    prob += T[i] >= VENTANAS_TIEMPO[i][0], f"R5a_TW_Inicio_{i}"
    prob += T[i] <= VENTANAS_TIEMPO[i][1], f"R5b_TW_Fin_{i}"

for i in NODOS:
    for j in NODOS:
        if i != j and j != 0: # No aplicar a las llegadas al depósito (opcional)
            for k in VEHICULOS:
                # R6: Secuencia de Tiempo (Restricción Big M)
                # T_i + s_i + t_ij - M * (1 - X_ijk) <= T_j
                prob += T[i] + TIEMPO_SERVICIO[i] + tiempo_viaje[(i, j)] - \
                        BIG_M * (1 - X[(i, j, k)]) <= T[j], \
                        f"R6_Secuencia_Tiempo_{i}_{j}_{k}"


# --- 6. RESOLUCIÓN DEL MODELO ---

print("Resolviendo el modelo VRP-TW...")
# Usamos el solver predeterminado de PuLP (CBC)
prob.solve()

# --- 7. EXTRACCIÓN Y VISUALIZACIÓN DE RESULTADOS ---

print("\n--- RESULTADOS DE LA OPTIMIZACIÓN ---")
print(f"Estado del Solucionador: {pl.LpStatus[prob.status]}")

if pl.LpStatus[prob.status] == 'Optimal':
    
    # 7.1. Función Objetivo
    distancia_optima = pl.value(prob.objective)
    print(f"\nDistancia Total Mínima (Z_min): {distancia_optima:.2f} km")

    # 7.2. Rutas Optimizadas
    print("\n--- Rutas de Vehículos ---")
    
    # Construir y mostrar las rutas
    for k in VEHICULOS:
        ruta = []
        # Verificar si el vehículo k se usó (salió del depósito)
        if pl.value(pl.lpSum(X[(0, j, k)] for j in CLIENTES)) > 0.9:
            
            # Buscar el primer nodo de la ruta
            nodo_actual = 0
            while True:
                ruta.append(nodo_actual)
                
                # Buscar el siguiente nodo (j)
                siguiente_nodo = -1
                for j in NODOS:
                    if nodo_actual != j and (nodo_actual, j, k) in X and pl.value(X[(nodo_actual, j, k)]) > 0.9:
                        siguiente_nodo = j
                        break
                
                nodo_actual = siguiente_nodo
                if nodo_actual == 0 or nodo_actual == -1:
                    ruta.append(0)
                    break
            
            # Calcular carga total del vehículo
            carga_total = sum(DEMANDAS[i] for i in ruta if i != 0)
            print(f"Vehículo {k} (Capacidad {CAPACIDAD_VEHICULOS[k]} uds, Carga Asignada {carga_total} uds):")
            print(f"  Ruta: {' -> '.join(map(str, ruta))}")
            
            # 7.3. Tiempos de Servicio
            print("  Tiempos de Servicio (Inicio de servicio / Ventana):")
            for i in ruta[:-1]: # Excluir el último 0 (llegada al depósito)
                hora_optima = VENTANAS_TIEMPO[0][0] + pl.value(T[i])
                hora_legible = f"{int(hora_optima // 60) + 8}:{int(hora_optima % 60):02d}"
                print(f"    Nodo {i}: {hora_legible} ({pl.value(T[i]):.2f} min). TW: {VENTANAS_TIEMPO[i][0]}-{VENTANAS_TIEMPO[i][1]} min.")

else:
    print("El modelo no encontró una solución óptima. Revise las restricciones (Puede ser INFASIBLE).")