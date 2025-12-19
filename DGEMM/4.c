#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <x86intrin.h>
#define UNROLL (4)
// Função para multiplicar duas matrizes usando dgemm
void dgemm(int n, double* A, double* B, double* C)
{
    for (int i = 0; i < n; i += UNROLL * 4)
        for (int j = 0; j < n; ++j)
        {
            __m256d c[UNROLL];
            for (int r = 0; r < UNROLL; r++)
                c[r] = _mm256_load_pd(C + i + r * 4 + j * n);


            for (int k = 0; k < n; k++)
            {
                __m256d bb = _mm256_broadcast_sd(B + j * n + k);
                for (int r = 0; r < UNROLL; r++) {
                    // Load elements from arrays A and perform manual multiply and add
                    __m256d a = _mm256_load_pd(A + n * k + r * 4 + i);
                    c[r] = _mm256_add_pd(c[r], _mm256_mul_pd(a, bb));
                }
            }          


            for (int r = 0; r < UNROLL; r++)
                _mm256_store_pd(C + i + r * 4 + j * n, c[r]);
        }
}


// Função para gerar uma matriz com valores double aleatórios no intervalo [0, 10]
void generateRandomMatrix(int rows, int cols, double *matrix) {
    for (int i = 0; i < rows * cols; i++) {
        // Gerar um número inteiro aleatório entre 0 e RAND_MAX
        int randomInt = rand();
       
        // Converter o número inteiro em um valor double no intervalo [0, 1]
        double randomDouble = (double)randomInt / RAND_MAX;
       
        // Escalar o valor para o intervalo [0, 10]
        matrix[i] = randomDouble * 10.0;
    }
}




int main() {
    srand(time(NULL)); // Inicializar a semente do gerador de números aleatórios


    // Tamanhos das matrizes
    int sizes[] = {256, 512, 1024, 2048, 4096, 8192};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);


    for (int run = 1; run <= 8; run++) {
        char filename[40];
        snprintf(filename, sizeof(filename), "matriz_c_instruction-level_paralelism_%d.txt", run);


        printf("Execution %d:\n", run);


        // Abrir um arquivo para salvar os tempos
        FILE *file = fopen(filename, "w");
        if (file == NULL) {
            perror("Erro ao abrir o arquivo para escrita");
            return 1;
        }


        for (int i = 0; i < num_sizes; i++) {
            int n = sizes[i]; // Tamanho da matriz


            // Aloca memória para as matrizes A, B e C
            double *A = (double *)malloc(n * n * sizeof(double));
            double *B = (double *)malloc(n * n * sizeof(double));
            double *C = (double *)malloc(n * n * sizeof(double));


            // Gere as matrizes A e B com valores aleatórios
            generateRandomMatrix(n, n, A);
            generateRandomMatrix(n, n, B);


            // Medir o tempo de início
            clock_t start = clock();


            // Realize a multiplicação das matrizes A e B e armazene o resultado em C
            dgemm(n, A, B, C);




            // Medir o tempo de término
            clock_t end = clock();


            // Calcular o tempo decorrido em segundos
            double elapsed_time = (double)(end - start) / CLOCKS_PER_SEC;


            printf("Matrix size: %dx%d, Execution time: %.3lf seconds\n", n, n, elapsed_time);


            // Gravar o tempo no arquivo
            fprintf(file, "Matrix size: %dx%d, Execution time: %.3lf seconds\n", n, n, elapsed_time);




            // Libere a memória alocada para as matrizes
            free(A);
            free(B);
            free(C);
        }


        // Fechar o arquivo
        fclose(file);


        printf("\n");
    }


    return 0;
}
