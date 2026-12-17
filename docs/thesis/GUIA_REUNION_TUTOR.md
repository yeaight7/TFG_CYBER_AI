# Guion para la tutoría del TFG

En el TFG he preparado un detector que señala posibles ataques en el tráfico de una red. Para ver hasta qué punto podía fiarme de él, me planteé una pregunta bastante concreta. Si lo entreno con datos de lunes a miércoles, ¿seguirá detectando los ataques del jueves y el viernes?

Te pongo un ejemplo de lo que ve el detector. Cuando abro una página web, mi ordenador y el servidor se envían información en pequeños trozos que llamamos paquetes. Puedo agrupar los de una misma comunicación y ver cuánto ha durado, cuántos paquetes se han enviado en cada sentido y qué tamaño tenían.

A ese resumen lo llamo flujo. Una sola visita a una página puede generar varios flujos y mi programa analiza cada uno por separado.

Usé un conjunto público de datos que se llama CICIDS2017. Son ocho archivos que recogen cinco días de tráfico. Imagínate una tabla en la que cada fila es un flujo. Una de las columnas, la etiqueta, me dice si ese flujo corresponde a tráfico normal o a un ataque.

Una de las primeras cosas que tuve que decidir fue qué información darle al programa. Por ejemplo, dejé fuera la hora exacta. Si un ataque se repite siempre a las diez, el programa podría aprenderse el horario y acertar sin haber reconocido nada raro en el tráfico.

La idea es tapar la columna de la etiqueta y pedirle al detector que elija. Si dice «permitir», da el flujo por normal. Si dice «bloquear», lo señala como posible ataque. Guardo lo que habría hecho para comprobar si ha acertado. Trabajo con tráfico ya grabado, así que en ningún momento corto una conexión.

Para enseñarle a decidir utilicé un algoritmo que ya existe, llamado QRDQN. En la memoria llamo agente a la parte del programa que elige entre permitir y bloquear. Yo preparé los datos y programé el sistema que le presenta cada flujo y le da puntos según lo que decida. También diseñé las pruebas para ver dónde acierta y dónde falla.

Imagina que el agente elige permitir. Destapo la etiqueta y resulta que era un ataque. Pierde cinco puntos. Si lo hubiera detectado, habría ganado un punto y medio. Si el flujo es normal, al permitirlo se queda en cero. Si lo marca como ataque, da una falsa alarma y pierde dos puntos.

Elegí esas puntuaciones pensando en lo que supone cada error. Una falsa alarma le hace perder tiempo a quien revisa los avisos. Un ataque que pase desapercibido puede causar daños antes de que alguien se dé cuenta. Por eso penalicé más dejar pasar un ataque.

¿Y cómo aprende a base de puntos? Al principio prueba las opciones al azar. Guarda lo que vio, lo que eligió y los puntos que recibió. Después repasa grupos de esos ejemplos y compara lo que esperaba ganar o perder con lo que pasó de verdad. A eso se le llama aprendizaje por refuerzo.

Si esperaba quedarse en cero al permitir un flujo y acabó perdiendo cinco, esa diferencia le sirve para corregir su estimación. Lo hace ajustando una red neuronal. Es la parte del programa que aprende a combinar la duración, el tamaño de los paquetes y otros datos del flujo.

Para que se entienda, voy a inventarme un ejemplo con diez flujos tan parecidos que el detector no sabe distinguirlos. Siete son normales y tres son ataques. Si permite los diez, acierta siete veces, pero los tres ataques que deja pasar le cuestan quince puntos. Si los bloquea todos, al hacer la cuenta pierde nueve puntos y medio. En ese ejemplo, le compensa bloquear aunque acierte menos veces.

Lo particular de QRDQN es que aprende a estimar cómo se reparten esas puntuaciones para cada opción. En la prueba recibe un flujo sin la etiqueta y ya no elige al azar. Compara los puntos que espera obtener de media al permitir y al bloquear, y elige la opción con la media más alta.

Solo cuenta lo que ocurre en ese flujo, porque la decisión no cambia el flujo que viene después. Ese ya está grabado.

Como tenía las etiquetas, quise compararlo con un modelo que aprende directamente de las respuestas correctas. Usé Random Forest, un conjunto de árboles de decisión. Cada árbol aprende a hacer preguntas sobre el flujo, por ejemplo, si ha durado más de cierto tiempo. El bosque combina sus respuestas.

En cada comparación, entrené a los dos con los mismos datos y reservé otros para evaluarlos. Conté los ataques que se les escapaban y las falsas alarmas. Si marcara todo como ataque, los detectaría todos, pero el detector me serviría de poco.

En la primera prueba mezclé los datos de los cinco días y reservé una quinta parte para evaluar. Los dos detectaron casi todos los flujos de ataque. El bosque dejó escapar menos y también dio menos falsas alarmas.

Al revisar esa prueba vi que casi una de cada cuatro filas tenía exactamente los mismos valores que alguna de las que había usado para entrenar. Entonces, ¿hasta qué punto los estaba poniendo a prueba con algo nuevo?

Y aquí vuelvo a la pregunta del principio. Entrené los dos modelos desde cero con los datos de lunes a miércoles y reservé el jueves y el viernes enteros para la prueba.

De cada cien flujos de ataque, el agente detectó unos cincuenta y el bosque unos ocho.

Ahora bien, por cada mil flujos normales, el agente dio unas cincuenta falsas alarmas y el bosque, una. Si me tocara revisar esos avisos, esa diferencia me importaría mucho.

También hice cuatro pruebas en las que reservé un archivo completo cada vez y entrené con los otros siete. En el de ataques web había más de dos mil flujos de ataque. El bosque detectó casi tres de cada cuatro. El agente detectó cuatro en total.

Quería ver también qué pasaba con tráfico de otra red. Recuperé el agente que había entrenado con la mezcla de los cinco días. Sin volver a entrenarlo, lo probé con dos millones de flujos de un laboratorio doméstico. En ese caso las etiquetas se asignaron según la actividad prevista en el laboratorio.

El agente detectó unos noventa y ocho de cada cien flujos de ataque. Aun así, se le escaparon más de ocho mil y dio casi doce mil falsas alarmas.

Si me hubiera quedado con la primera prueba, habría pensado que el problema estaba casi resuelto. Al separar los días vi que el agente detectaba más ataques que el bosque, pero seguía dejando pasar la mitad. Por eso, aunque en el laboratorio funcionó bien, todavía no me fiaría de él para bloquear tráfico en otra red.

Yo repetiría la primera prueba con un cambio. Agruparía las filas que tienen los mismos valores y dejaría cada grupo entero en el entrenamiento o en la prueba. Así podría ver cuánto cambia el resultado al evitar esas coincidencias. ¿Cómo ves tú esa idea de cara a la defensa?
