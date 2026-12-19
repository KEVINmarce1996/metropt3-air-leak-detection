# Detección de fugas de aire en el compresor de un tren: qué funciona, qué no y un error que corregí

**Resultado en una línea:** un modelo supervisado detectó 2 de 3 fugas a los 12 a 18 minutos de iniciadas, con 0.1 falsas alarmas por semana. Ningún método anticipó las fugas de forma confiable. En el camino encontré y corregí un error propio que inflaba los resultados.

> ⚠️ **Limitación principal:** el dataset tiene solo **4 fallas reales**. Esto es una demostración de método, no una validación estadística.

## Datos
- **[MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)** (UCI Machine Learning Repository, licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Los datos no se incluyen en este repositorio: sensores del compresor de aire de un tren del metro de Porto.
- 1,516,948 lecturas, una cada 10 segundos, del 1 de febrero al 1 de septiembre de 2020.
- 4 fugas de aire reportadas por la empresa.
- Para reproducirlo: descarga el CSV desde UCI y ejecuta `python analisis_metropt3.py "MetroPT3(AirCompressor).csv" figuras` y `python comparar_modelos.py "MetroPT3(AirCompressor).csv" figuras`.

## Método
1. **Partición por fecha, sin mirar el futuro:** se entrena con febrero y marzo (sin fallas) y se prueba con abril a agosto.
2. **Regla física:** % de la última hora con el motor del compresor encendido (corriente > 1 A). El umbral es el percentil 99.9 del entrenamiento.
3. **Isolation Forest:** detección de anomalías con 22 variables por minuto. El puntaje se suaviza con una mediana de 30 minutos y el umbral es el percentil 99 del entrenamiento.
4. **Evaluación:** una falla cuenta como anticipada si la primera alarma llega 2 horas o más antes de su inicio. Las alarmas fuera de las fallas (y de las 6 horas previas) cuentan como falsas.

## Resultados (el script se ejecutó dos veces con números idénticos)

| Método | Fugas detectadas | Avisadas ≥ 2 h antes | Falsas alarmas |
|---|---|---|---|
| Regla física (% encendido) | 0 de 4 | 0 de 4 | 0 por semana |
| Isolation Forest | 4 de 4, entre 0.1 y 3 h **después** del inicio | 0 de 4 | 5.9 por semana |

(Más algoritmos en la sección de comparación.)

![Durante la fuga el compresor trabaja casi sin parar](figuras/1_fuga_compresor.png)

Durante las fugas, el compresor pasa en mediana el 100 % del tiempo encendido, frente a 46 % en operación normal.

![La señal existe, pero también aparece sin fallas](figuras/2_senal_no_exclusiva.png)

El problema es que "1 hora entera encendido" también ocurre sin fallas: en el 5.8 % de los minutos normales del periodo de prueba (95.4 % durante las fugas). En el entrenamiento ya ocurría en el 3.4 % de los minutos, así que un umbral honesto no logra separar la fuga de la operación normal.

![Una limpieza de datos inflaba el resultado](figuras/3_error_corregido.png)

**El error que encontré:** en una versión anterior, un `dropna()` sobre otra variable borraba justo las horas con el compresor 100 % encendido, que son las típicas de una fuga. Con ese error, la regla "detectaba" 3 de 4 fugas con 1 falsa alarma por semana. Corregido, detecta 0 de 4. Lo encontré al rehacer todo en un solo script desde cero.

## Comparación de algoritmos

Los hiperparámetros se fijaron de antemano y el umbral salió solo del entrenamiento (percentil 99 del puntaje). Los supervisados se entrenaron hasta el 15 de mayo, con 1 sola falla, y se evaluaron en las 3 siguientes con umbral 0.5. La combinación (supervisado + puntaje de Isolation Forest como variable extra) se definió antes de ver resultados.

| Algoritmo | Fugas detectadas | Retraso tras el inicio | Falsas alarmas por semana |
|---|---|---|---|
| Isolation Forest | 4/4 | 0.1 a 3 h | 5.9 |
| LOF (k=20) | 3/4 | 0 a 0.8 h | 13.6 |
| One-Class SVM | 3/4 | hasta 0.1 h (*) | 9.7 |
| Autoencoder liviano | 3/4 | hasta 0.1 h (*) | 7.8 |
| Supervisado (gradient boosting) | 2/3 | 0.2 a 0.3 h | 0.1 |
| Supervisado + Isolation Forest | 2/3 | 0.2 h | 0.5 |

(*) One-Class SVM y el autoencoder tienen una alarma 6 h antes de la 4.ª fuga, justo en el borde de la ventana. Con 8 a 10 falsas alarmas por semana, lo más probable es que sea casualidad.

![Los modelos supervisados casi no dan falsas alarmas](figuras/4_comparacion_algoritmos.png)

Combinar ambos modelos no mejoró al supervisado solo. Si 5.9 falsas alarmas por semana son aceptables depende del costo de revisar el compresor frente al de una fuga no detectada, que no se conoce aquí.

## Qué aprendí
- Un resultado negativo bien medido vale más que uno positivo que no se reproduce.
- Una limpieza de datos que parece inocente puede borrar justo la señal que buscas.
- Detectar una falla en curso es posible; anticiparla requiere señales previas que estos datos no tienen.
- Con 1 sola falla para entrenar, el buen resultado del modelo supervisado es prometedor pero frágil.

## Próximos pasos posibles
- Probar la versión de 2022 del dataset de Porto, que incluye una fuga de aceite más larga.
- Agregar una IA que redacte el aviso para el técnico cuando se detecta una falla en curso.

---
Kevin AML - DS
