import random
import time
import sys


def gerar_matriz(num_linhas, num_colunas):
    matriz = []
    for _ in range(num_linhas):
        linha = [random.randint(1, 10) for _ in range(num_colunas)]
        matriz.append(linha)
    return matriz


def multiplicar_matrizes(matriz1, matriz2):
    linhas_matriz1 = len(matriz1)
    colunas_matriz1 = len(matriz1[0])
    linhas_matriz2 = len(matriz2)
    colunas_matriz2 = len(matriz2[0])


    if colunas_matriz1 != linhas_matriz2:
        raise ValueError("O número de colunas da matriz1 deve ser igual ao número de linhas da matriz2")


    resultado = [[0 for _ in range(colunas_matriz2)] for _ in range(linhas_matriz1)]


    for i in range(linhas_matriz1):
        for j in range(colunas_matriz2):
            for k in range(colunas_matriz1):
                resultado[i][j] += matriz1[i][k] * matriz2[k][j]


    return resultado


for i in range(2,8):
    with open(f"matriz_python_4096_{i}.txt", "w") as arquivo:
        original_stdout = sys.stdout
        sys.stdout = arquivo


       
        "Calculo da matriz 4096 x 4096"


        matriz_A = gerar_matriz(4096, 4096)
        matriz_B = gerar_matriz(4096, 4096)
        inicio = time.time()
        matriz_C = multiplicar_matrizes(matriz_A, matriz_B)
        fim = time.time()
        print(f"Execution time for 4096 x 4096 matrix: {round(fim - inicio,3)} seconds")




        sys.stdout = original_stdout
