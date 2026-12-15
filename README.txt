PROYECTOS DE EXTENSIÓN UNAL: HERMES + QUIPU
===========================================

Análisis estadístico replicable de los proyectos de extensión de la Universidad Nacional de
Colombia, con datos integrados de Hermes (seguimiento técnico y administrativo) y Quipu
(sistema financiero). Trabajo final de la Especialización en Estadística (UNAL Manizales, 2026)
y del curso de Series de Tiempo.

El mismo código corre para toda la universidad o para una sola sede.


1. INSTALACIÓN (una sola vez)
-----------------------------
Requisitos: Python 3.11 o superior y VS Code con la extensión de Python.

En una terminal de VS Code, ubicada en esta carpeta:

    python -m venv .venv
    .venv\Scripts\activate              (Windows)
    source .venv/bin/activate           (macOS / Linux)
    pip install -e ".[completo,dev]"

Después, en VS Code: Ctrl+Shift+P > "Python: Select Interpreter" > elegir el de .venv.
Si ya lo tenía instalado con la estructura anterior (carpeta src/), repita pip install -e ".[completo,dev]"
después de actualizar: el paquete ahora está en la raíz (extension_unal/).


2. DATOS
--------
Copie los archivos exportados de cada corte en la carpeta data/raw/:

    Archivo                          Patrón que se busca                       Obligatorio
    Quipu, un TXT por sede           *QUIPU_*.TXT (la sede sale del nombre,    Sí
                                     p. ej. ..._QUIPU_MANIZALES.TXT)
    Hermes, reporte de proyectos     *Hermes*Proyectos*.xlsx (pueden ser       Sí
                                     varios; se unen)
    Consolidado de alertas           *alertas*.xlsx                            No
    Correcciones de entidades        *correcciones_entidades*.csv (nit,nombre) No
    IPC del DANE (M6, pesos          *IPC*Indices*.xlsx (anex-IPC-Indices-     No (sin él, M6
      constantes)                    <mes><año>.xlsx, "Índices - Serie de      queda en pesos
                                     empalme", página técnica del IPC)         corrientes)

Los patrones se cambian en config.toml. La carpeta data/ NO se sube a GitHub.


3. EJECUTAR
-----------
Desde la terminal:

    python -m extension_unal                    (todos los módulos)
    python -m extension_unal --modulos m6       (un solo módulo)

Los resultados quedan en outputs/<fecha de corte>_NACIONAL/:
  datos_integrados.csv        una fila por proyecto, Hermes y Quipu unidos
  M0_datos/
      M0_lectura.txt          explicación de los resultados en lenguaje sencillo (empezar aquí)
      M0_datos.xlsx           indicadores clave, cobertura, concordancia, diccionario de variables
                              y descriptivo (resumen numérico y frecuencias)
      1_valor_y_duracion.png
  M1_tiempo/
      M1_lectura.txt          tiempo hasta la liquidación (empezar aquí)
      M1_tiempo.xlsx          población, curvas, plazo, log-rank (simple y estratificada),
                              supuestos, modelo AFT, diagnóstico log-logístico, IC robustos por
                              director, sensibilidad sin valor, evento según Quipu, censurados,
                              exclusiones y liquidaciones inmediatas
      1_liquidacion.png, 2_diagnostico_cox_snell.png, 3_modelo_factores.png
  M2_actores/
      M2_lectura.txt          sedes y facultades frente a lo esperado (empezar aquí)
      M2_actores.xlsx         resumen, diagnóstico del modelo de ajuste, sedes, facultades y
                              entidades (O/E con colas exactas y sobredispersión phi)
      1_embudo_sede.png
  M3_alerta/
      M3_lectura.txt          pronóstico de la categoría de la Matriz (empezar aquí)
      M3_alerta.xlsx          datos, selección de variables, elección del modelo, desempeño en la
                              prueba, momentos, categorías, fuga por prórrogas, vigentes
      M3_pronostico_proyectos_vigentes.csv   cada proyecto sin liquidar: semáforo hoy,
                              probabilidad de cada categoría y categoría esperada
      1_categorias_pronostico_vs_observado.png
  M4_portafolio/
      M4_lectura.txt          portafolio, concentración y puente (empezar aquí)
      M4_portafolio.xlsx      portafolio, ANOVA del valor (con supuestos y Games-Howell),
                              concentración (Gini) y puente con la Parte I
      1_lorenz.png
  M5_dependencia/
      M5_lectura.txt          dependencia de pocos directores (empezar aquí)
      M5_dependencia.xlsx     estructura de la red y fragilidad (retiro dirigido frente a azar)
      1_fragilidad.png
  M6_serie/
      M6_lectura.txt          explicación paso a paso del análisis de la serie (empezar aquí)
      M6_serie.xlsx           serie, preparación, raíz unitaria, identificación, candidatos,
                              coeficientes, diagnóstico, efecto de 2020 por candidato, validación
                              (último año y origen móvil), atípicos, pronóstico
      1_serie.png, 2_fac_facp.png, 3_pronostico.png
      Tiempo: los modelos candidatos se estiman en paralelo (todos los núcleos menos uno; se
      cambia con la variable de entorno M6_NUCLEOS). La identificación queda en outputs/.cache:
      si los datos y el código no cambian, la siguiente ejecución la lee en un segundo.

Pruebas: pytest (usan los archivos de data/raw).

3.0 DOCUMENTO FINAL EN LATEX
----------------------------
El documento está en documento/main.tex (clase article, APA 7 con biblatex y Biber) y su
bibliografía verificada en documento/referencias.bib. Las cifras, tablas y figuras no se
copian a mano: salen del último análisis.

    python -m extension_unal                     (análisis nacional)
    python -m extension_unal.latex               (escribe documento/generado/ y documento/figuras/)

Luego, compilar:
- Localmente: cd documento ; latexmk -pdf main.tex   (requiere TeX Live o MiKTeX con biber)
- En Overleaf: subir main.tex, referencias.bib y las carpetas generado/ y figuras/; en
  Menu > Settings dejar el compilador pdfLaTeX (Biber se usa solo).
En el texto, \cifra{clave} escribe una cifra del análisis (p. ej. \cifra{m1_mediana}); \tabla{clave}
y \figura{clave} insertan una tabla editada (documento/generado/tab_<clave>.tex) o una figura. Si
algo falta, aparece en negrita como [RESULTADO PENDIENTE]. El catálogo de tablas, figuras y cifras
está en extension_unal/latex.py (listas TABLAS y FIGURAS, función cifras). generado/ y figuras/ contienen datos institucionales: no se suben a
GitHub (están en .gitignore).


3.1 EJECUTAR POR CELDAS (como los chunks de RStudio o las celdas de Colab)
--------------------------------------------------------------------------
analisis.py es un solo cuaderno, dividido en celdas con la marca "# %%", que sigue el orden del
documento: M0 (datos e integración), M1 (tiempo), M2 (actores), M3 (alerta), M4 (portafolio y
puente), M5 (dependencia), M6 (serie) y la exportación al documento. Cada celda hace un paso y
explica para qué sirve; cada módulo termina con "Mx Guardar resultados".

Requisitos (una vez): extensión "Jupyter" de Microsoft en VS Code (la sugiere al abrir el
proyecto) y ipykernel, que se instala con pip install -e ".[completo]".

Uso:
  1. Abrir analisis.py. Encima de cada "# %%" aparecen "Run Cell", "Run Below" y "Debug Cell".
  2. "Run Cell" (o Shift + Enter) ejecuta ese bloque; el resultado sale en la ventana
     interactiva de la derecha. La primera vez se elige el intérprete .venv.
  3. Ejecutar las celdas en orden, de arriba hacia abajo: cada una usa lo que calculó la anterior.
  4. Las celdas "Guardar resultados" escriben los mismos archivos que python -m extension_unal.

Las celdas llaman a las mismas funciones que la ejecución completa, así que los resultados son
idénticos. El .py no guarda resultados; si se exporta a .ipynb, ese archivo sí los guarda y no se
sube (está en .gitignore).


4. REGLAS DE INTEGRACIÓN
------------------------
- Quipu trae una fila por proyecto y fuente de financiación; se resume a una fila por proyecto.
- La llave de Quipu es EMPRESA + CÓDIGO: el mismo código existe en empresas distintas.
- El cruce con Hermes se hace por empresa + código. Si no coincide, se acepta el cruce solo por
  código cuando ese código es único en Quipu y ambos registros son de la misma sede.
- El valor del proyecto se toma de Hermes. Quipu lo sobreestima porque, al cambiar de vigencia,
  vuelve a sumar el saldo de la vigencia anterior.
- Las alertas de Hermes tienen problemas de configuración: se usan como dato auxiliar.
- Se excluyen los registros de "Sede Pruebas".
- Etapa del ciclo de vida (columna "etapa" en datos_integrados.csv):
    En formulación  "1. Formulación & Legalización" sin subestado: aún no empieza ejecución.
    Establecido     "2. Ejecución" y "3. Liquidación" sin subestado, y "3. Liquidación - Liquidado".
    No vigente      cualquier otro subestado (estudio de mercado finalizado, propuesta desistida,
                    no aceptada o no avalada, prospecto no autorizado, proyecto no aprobado,
                    aprobado pero no aceptado, firmado sin aprobación, derogado, para liquidar).
                    Salió del ciclo de vida y no pasará al siguiente estado.
  Los análisis (cobertura, concordancia, discrepancias, supervivencia y series) usan solo los
  establecidos. Las otras etapas solo se describen.
- Entidades contratantes: el documento se lee aunque venga con puntos, guion, saltos de línea o
  caracteres extraños (891.480.035-9, 8600|29924-7); los NIT extranjeros alfanuméricos se
  conservan. El nombre de cada NIT se toma, en este orden: del nombre más frecuente en Hermes
  para ese NIT; del archivo de correcciones del usuario. Si ninguno lo tiene, queda como
  "NIT <número>". Para corregirlo, cree data/raw/correcciones_entidades.csv así:
      nit,nombre
      811014994,Compañía de Galletas Noel S.A.S
- Entidades contratantes: se identifican por NIT. Si el NIT trae el dígito de verificación
  (10 dígitos que empiezan por 8 o 9 y el último es el dígito correcto según la DIAN), se quita,
  para que la misma entidad no aparezca dos veces.
- Plazo normativo y semáforo de liquidación (base.py; mismas reglas de la Matriz de Seguimiento a
  Proyectos de Extensión, instrumento de elaboración propia del autor, no estándar de la Universidad):
    plazo = FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION (60 días sin contrato; 6 meses con
            entidad contratante; 180 días si falta). La fecha real de liquidación es FECHA FIN
            PROCESO LIQUIDACION.
    meses vencidos = días / 30 hasta la fecha de corte. 0 no vencido; 1 baja <= 6; 2 media <= 10;
            3 media alta <= 15; 4 alta <= 25; 5 extemporaneidad > 25; 6 N/A sin fecha.
    Dos escalas: desde FECHA FIN EJECUCION y desde FECHA LIQUIDACION QUIPU.
    Se usa en M1 (plazo registrado), M2 (indicador) y M3 (pronóstico).
- Entidades sin NIT: Hermes las registra con un número negativo ("N.I.T. -1885 - ...") que es un
  código interno; se conserva como H1885.


5. ESTRUCTURA
-------------
    README.txt                este archivo
    config.toml               rutas, patrones de archivos, sede, fecha de corte, semilla
    pyproject.toml            paquete e instalación (pip install -e ".[completo,dev]")
    requirements.txt          versiones probadas de las librerías
    analisis.py               cuaderno por celdas con todo el análisis (ver 3.1)
    extension_unal/
        base.py               texto, fechas, sedes, configuración, lectura de archivos, salida a
                              Excel y semáforo de liquidación
        estadistica.py        Wilson, kappa, Hosmer-Lemeshow y embudo observado/esperado con
                              distribución exacta (Poisson-binomial)
        m0_datos.py           M0 datos e integración, diccionario de variables y descriptivo
        m1_tiempo.py          M1 tiempo hasta la liquidación
        m2_actores.py         M2 actores (sedes y facultades frente a lo esperado)
        m3_alerta.py          M3 alerta temprana
        m4_portafolio.py      M4 portafolio, concentración y puente
        m5_dependencia.py     M5 dependencia de pocos directores
        m6_serie.py           M6 evolución mensual
        latex.py              cifras, tablas y figuras para documento/main.tex
        __main__.py           punto de entrada (python -m extension_unal)
    tests/test_pipeline.py    pruebas (pytest)
    docs/DICCIONARIO_DATOS.txt   diccionario de datos y diagnóstico de las fuentes
    documento/main.tex        documento final; referencias.bib (bibliografía verificada)
    documento/generado/, documento/figuras/   se generan con python -m extension_unal.latex
                              (no se versionan)
    data/raw/                 archivos de entrada (no se versionan)
    outputs/                  resultados (no se versionan)


6. HOJA DE RUTA
---------------
    M0 Datos e integración      Cruce, cobertura, concordancia, diccionario, descriptivo   Listo
    M1 Tiempo hasta liquidar    Kaplan-Meier, log-rank, Cox (supuesto) y modelo AFT         Listo
    M2 Actores                  Observado/esperado ajustado por tipo y embudo por sede      Listo
    M3 Alerta temprana          AFT -> categoría de la Matriz; validación temporal          Listo
    M4 Portafolio y puente      ANOVA, Gini y Lorenz, puente con la Parte I                 Listo
    M5 Dependencia              Red director-entidad y fragilidad                           Listo
    M6 Evolución mensual        Valor ejecutado mensual real; Box-Jenkins con intervención  Listo
    Documento                   LaTeX (documento/main.tex) con cifras del análisis          Listo
    Web                         Aplicación en Streamlit sobre este mismo paquete            Futuro


7. PROBLEMAS FRECUENTES EN WINDOWS
----------------------------------
a) "No module named 'pandas'" al ejecutar.
   Las librerías se instalaron fuera del entorno del proyecto. La línea de la terminal debe
   empezar con (.venv) antes de correr pip install. Si no aparece, active el entorno con
   .venv\Scripts\activate y vuelva a instalar.

b) "Could not install packages due to an OSError ... Windows Long Path support".
   Windows limita por defecto las rutas de archivo a 260 caracteres. Algunas librerías
   (statsmodels) traen archivos con rutas muy largas y, si la carpeta del proyecto ya tiene
   una ruta larga, se pasa del límite. Dos soluciones:
   - Activar las rutas largas (una sola vez, en PowerShell como administrador):
       New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
     Después cerrar y abrir VS Code y repetir pip install.
   - O ubicar el proyecto en una ruta corta, por ejemplo C:\Proyectos\extension-unal-hermes-quipu.

c) La terminal no muestra (.venv) o sale "la ejecución de scripts está deshabilitada en este sistema".
   PowerShell bloquea por defecto el script que activa el entorno. Una sola vez, en la terminal:
       Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   (responda S si lo pregunta). Luego: .venv\Scripts\activate. Si la carpeta .venv no existe,
   créela antes con: python -m venv .venv. Con el intérprete de .venv elegido en VS Code
   (Ctrl+Shift+P > Python: Select Interpreter), cada terminal nueva se abre ya activada.

d) Versión de pandas.
   La librería lifelines (análisis de supervivencia) exige pandas menor que 3.0, por eso pip
   instala pandas 2.x. El código funciona con pandas 2.x y 3.x.
