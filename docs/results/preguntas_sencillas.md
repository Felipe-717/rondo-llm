# Comparación: modelo anterior vs. modelo nuevo (rondo-en)

## Parámetros

- Preguntas: las 12 de abajo, las mismas que se usaron con el modelo anterior. Top-k 40 en todas las ejecuciones. Penalización de repetición 1.0 (valor por defecto de `scripts/sample.py`).
- Semilla: 1 en todas las ejecuciones, salvo BASE a temperatura 0, que en el modelo anterior usó semilla 0. A temperatura 0 la semilla no altera la salida.
- Tokens máximos nuevos: BASE a temperatura 0 = 60; BASE a temperatura 0.8 = 70; SFT, DPO y GRPO = 70. Se dedujeron de la longitud de `tokens` en los logs antiguos: todas las respuestas de BASE alcanzan el tope, y en SFT y DPO diez u once de doce alcanzan 70 (las demás terminan antes con token de parada).
- Modo chat: SFT, DPO y GRPO con `--chat`; BASE como continuación de texto sin `--chat`.
- Modelo anterior: 196M parámetros, 675M tokens. Modelo nuevo: otra ejecución, 936M tokens (pre + SFT + SFT con trazas + DPO + GRPO). Configuración nueva: ancho 1024, 3 pasadas (loops), contexto 512, vocabulario 49.152.
- Columnas: ANTERIOR = ejecución de 675M tokens. NUEVA = ejecución inglesa de 936M tokens. GRPO nuevo aparece solo como columna extra; no tiene equivalente antiguo.

## Respuestas por pregunta

### Temperatura 0

#### P1. `The water cycle is the process by which water`

**BASE**

- **ANTERIOR**

>  flows through the earth and into the atmosphere.
> The water cycle is the process by which water flows through the earth and into the atmosphere.
> The water cycle is the process by which water flows through the earth and into the atmosphere.
> The water cycle is the process by which water flows through the

- **NUEVA**

>  is transported to the surface of the earth. The water is then transported to the surface of the earth and then transported to the surface of the earth. The water is then transported to the surface of the earth and then transported to the surface of the earth.
> The water cycle is the process by which

**SFT**

- **ANTERIOR**

> The water cycle is a continuous process by which water is released into the atmosphere through a series of processes. The water cycle begins with the release of water from the oceans, where it is released into the atmosphere through a series of processes.
>
> The water cycle begins with the release of water from the oceans, where it is released into the atmosphere through

- **NUEVA**

> The water cycle is a process that occurs when water is released into the atmosphere, which is the atmosphere of the Earth. The atmosphere is composed of water, which is the surface of the Earth, which is the surface of the Earth. The atmosphere is composed of water, which is the surface of the Earth, which is the surface of the Earth.

**DPO**

- **ANTERIOR**

> The water cycle is a continuous process by which water is released into the atmosphere through a series of processes. The water cycle begins with the release of water from the oceans, where it is released into the atmosphere through a series of processes.
>
> The water cycle begins with the release of water from the oceans, where it is released into the atmosphere through

- **NUEVA**

> The water cycle is the process by which water is the water cycle. The water cycle is the water cycle, and the water cycle is the water cycle. The water cycle is the water cycle, and the water cycle is the water cycle.
>
> The water cycle is the water cycle, and the water cycle is the water cycle. The water cycle

**GRPO nuevo (columna extra)**

- **NUEVA**

> The water cycle is the process by which water is the water cycle. If the water cycle is the water cycle, it means that the water cycle is the water cycle.
>
> To find the water cycle, we can use the formula for the water cycle:
>
> Water cycle = (water cycle / water cycle) * 100
>

#### P2. `Photosynthesis is the process that plants use to`

**BASE**

- **ANTERIOR**

>  produce energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis is the process of converting sunlight into energy. Photosynthesis

- **NUEVA**

>  produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants use photosynthesis to produce energy. Plants

**SFT**

- **ANTERIOR**

> Photosynthesis is a process that plants use to convert light energy into energy. The process begins with the conversion of light energy into energy. The process begins with the conversion of light energy into energy.
>
> Light energy is used to convert light energy into energy. This is achieved through the conversion of light energy into energy. The process begins with the conversion

- **NUEVA**

> Photosynthesis is a process that plants use to convert sunlight, sunlight, and water into glucose, which is a byproduct of the process. It involves converting sunlight into glucose, which is a byproduct of the process, which is a byproduct of the process. The process begins with the sun, which is a byproduct of the process, which is a byproduct of

**DPO**

- **ANTERIOR**

> Photosynthesis is a process that plants use to convert light energy into energy. The process begins with the conversion of light energy into energy. The process begins with the conversion of light energy into energy.
>
> Light energy is used to convert light energy into energy. This process is often referred to as the "light-harvesting" method. The light

- **NUEVA**

> Photosynthesis is a process that plants use to produce plants and produce plants. It is a process that plants use to produce plants and produce plants.
>
> Photosynthesis is the process that plants use to produce plants and produce plants, making it easier to produce plants and produce plants. It is a process that plants use to produce plants and produce plants,

**GRPO nuevo (columna extra)**

- **NUEVA**

> Photosynthesis is the process that plants use to produce plants and produce plants. It is a process that plants produce plants and produce plants, making it a natural choice for plants.
>
> Photosynthesis is the process that plants use to produce plants and produce plants, making it a natural choice for plants. It is a natural choice for plants, and plants

#### P3. `The French Revolution began in 1789 when`

**BASE**

- **ANTERIOR**

>  Napoleon Bonaparte was crowned emperor of France. He was crowned emperor of France in 1790.
> The French Revolution was a period of time that was marked by the arrival of Napoleon Bonaparte in France in 1791. The French Revolution was a period of time that was marked by

- **NUEVA**

>  the French Revolution was a turning point in the history of the French Revolution. The French Revolution was a turning point in the history of the French Revolution. The French Revolution was a turning point in the history of the French Revolution. The French Revolution was a turning point in the history of the French Revolution.

**SFT**

- **ANTERIOR**

> The French Revolution was a pivotal moment in the French Revolution, marking a significant shift in the French Revolution. The French Revolution, known as the French Revolution, was a pivotal moment in the French Revolution, marking a significant shift in the French Revolution.
>
> The French Revolution, known as the French Revolution, saw a significant shift in the French Revolution.

- **NUEVA**

> The French Revolution was a pivotal moment in the modern world, with the French Revolution becoming a staple of the modern world.

**DPO**

- **ANTERIOR**

> The French Revolution, known as the French Revolution, was a pivotal moment in the French Revolution. The revolution, known as the French Revolution, was a series of events that led to the development of the French Revolution.
>
> The first revolution, known as the French Revolution, was a series of events that led to the development of the French Revolution.

- **NUEVA**

> The French Revolution began in 1789 when 1789 was divided by 1789. To find the French Revolution began, we need to subtract the number of French Revolution from the original number of French Revolution.
>
> 1789 (original number of French Revolution) - 1789 (number

**GRPO nuevo (columna extra)**

- **NUEVA**

> The French Revolution started with 1789 when 1789 is divided by 1789. To find the French Revolution, we divide the French Revolution's final number by the French Revolution's final number:
>
> 1789 ÷ 1789 = 17
>
> So, the French

#### P4. `The capital of France is`

**BASE**

- **ANTERIOR**

>  the French capital of France. The French capital of France is the capital of France.
> The French capital of France is the capital of France. The French capital of France is the capital of France.
> The French capital of France is the capital of France. The French capital of France is the capital

- **NUEVA**

>  the capital of the French Republic. It is located in the southern part of the country, and is located in the southern part of the country. The capital is located in the city of Paris, and is located in the city of Paris.
> The capital of France is located in the city of Paris

**SFT**

- **ANTERIOR**

> The capital of France is Étienne, a city renowned for its historical landmarks, cultural landmarks, and cultural landmarks. Étienne is a city renowned for its historical landmarks, including the Palace of Versailles, the Palace of Versailles, and the Palace of Versailles. Étienne is a city renowned for its historical landmarks, including the Palace of Versailles

- **NUEVA**

> The capital of France is Paris.

**DPO**

- **ANTERIOR**

> The capital of France is Étienne, a city renowned for its historical landmarks, cultural landmarks, and cultural landmarks. Étienne is a city renowned for its historical landmarks, including the Palace of Versailles, the Palace of Versailles, and the Palace of Versailles. Étienne is a city renowned for its historical landmarks, including the Palace of Versailles

- **NUEVA**

> The capital of France is 1000 meters. The capital of France is 1000 meters.
>
> The capital of France is:
> 1000 meters (the capital of France) - 1000 meters (the capital of France) = 100 meters
>
> So, the capital of

**GRPO nuevo (columna extra)**

- **NUEVA**

> The capital of France is 1000 meters. The capital of France is 1000 meters.
>
> The capital of France is:
> 1000 meters (the capital of France) - 1000 meters (the capital of France) = 100 meters
>
> So, the capital of

#### P5. `In physics, Newton's second law states that`

**BASE**

- **ANTERIOR**

>  the laws of motion are not always understood by the naked eye. The laws of motion are not understood by the naked eye.
> The laws of motion are not understood by the naked eye. The laws of motion are not understood by the naked eye. The laws of motion are not understood by the naked

- **NUEVA**

>  the force of a force is proportional to the force of the force. In physics, the second law states that the force of a force is proportional to the force of the force.
>
> Newton's second law states that the force of a force is proportional to the force of the force. In physics

**SFT**

- **ANTERIOR**

> In Newton's second law, the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states

- **NUEVA**

> The second law states that if a function is a function of a function, then the function is a function of a function. This property is often used in physics, engineering, and other areas of mathematics.
>
> The second law states that if a function is a function, then the function is a function of a function. This property is often used

**DPO**

- **ANTERIOR**

> In Newton's second law, the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states that the first law states

- **NUEVA**

> In physics, the second law states that if the first law is the second law, it is the third law. The second law states that if the first law is the second law, it is the third law.
>
> In physics, the second law states that if the first law is the second law, it is the third law. The second

**GRPO nuevo (columna extra)**

- **NUEVA**

> In physics, the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the second law states that if the

#### P6. `Albert Einstein was born in`

**BASE**

- **ANTERIOR**

>  1852 in New York, New York, and in 1852 in New York. He was a child and was a child at the age of 18. He was a child at the age of 18. He was a child at the age of 

- **NUEVA**

>  1889 in the town of Leningrad, Germany. He was a German-born physicist, and was the first to study the theory of relativity. He was a member of the German Academy of Sciences, and was awarded the Nobel Prize in Physics in 1900.

**SFT**

- **ANTERIOR**

> Albert Einstein was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was

- **NUEVA**

> Albert Einstein was born in 1989.

**DPO**

- **ANTERIOR**

> Albert Einstein was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was born in the United States of America in 1900. He was born in the United States of America in 1900, and he was

- **NUEVA**

> Albert Einstein was born in 150000000000000000000000000000000000000000000000000000000000000

**GRPO nuevo (columna extra)**

- **NUEVA**

> Albert Einstein was born in 150000000000000000000000000000000000000000000000000000000000000

#### P7. `The mitochondria is the organelle that`

**BASE**

- **ANTERIOR**

>  produces energy. It is the building material of the mitochondria.
> The mitochondria are the building material of the mitochondria. They are the building material of the mitochondria.
> The mitochondria are the building material of the mitochondria. They are the building material of the mitochondria.
> The mitochondria are the building material of

- **NUEVA**

>  is responsible for the energy of the body. The mitochondria are the main source of energy for the body. The mitochondria are the main source of energy for the body.
> The mitochondria are the main source of energy for the body. The mitochondria are the main source of energy for the body. The mitochondria

**SFT**

- **ANTERIOR**

> The mitochondria are the organelles responsible for the process of cellular respiration. They are the organelles responsible for the process of cellular respiration, which involves the use of energy from the mitochondria to convert glucose into energy. The mitochondria are responsible for the process of cellular respiration, which involves the use of energy from the mitochondria to convert glucose into energy.

- **NUEVA**

> The mitochondria are the organelle that

**DPO**

- **ANTERIOR**

> The mitochondria are the organelles responsible for the process of cellular respiration. They are the organelles responsible for the process of cellular respiration, which involves the use of energy from the mitochondria to convert glucose into energy. The mitochondria are responsible for the process of cellular respiration, which involves the use of energy from the mitochondria to convert glucose into energy.

- **NUEVA**

> The mitochondria is the organelle that is a organelle that is a organelle that is a organelle that is a organelle that is a organelle that is a organelle.

**GRPO nuevo (columna extra)**

- **NUEVA**

> The mitochondria is the organelle that is a whole number, and the number of people is the same as the number of people.

#### P8. `To solve a quadratic equation, you can`

**BASE**

- **ANTERIOR**

>  solve a quadratic equation using the following steps:
> - Find the quadratic equation and find the quadratic equation.
> - Find the quadratic equation and find the quadratic equation.
> - Find the quadratic equation and find the quadratic equation.
> - Find the quadratic equation and find the quadratic equation.
> - Find

- **NUEVA**

>  use the quadratic formula.
>
> The quadratic formula is a quadratic equation that is written in terms of the coefficients of the variables. The coefficients of the variables are the coefficients of the variables.
>
> The quadratic formula is a quadratic equation that is written in terms of the coefficients of the variables. The

**SFT**

- **ANTERIOR**

> To solve a quadratic equation, we can use the quadratic formula, which states that the sum of the two equations is given by the product of the product of the two equations. Let's start by considering the quadratic equation:
>
> a = 2x - 1
> b = 3x - 2
> c = 3x -

- **NUEVA**

> To solve this problem, we can start by solving the equation. We can start by solving the equation, which is the quadratic equation. We can start by solving the equation, which is the quadratic equation. 
>
> First, we can solve the equation by solving the equation. We can solve for the quadratic equation by solving the equation. Then, we

**DPO**

- **ANTERIOR**

> To solve a quadratic equation, we can use the quadratic formula, which states that the sum of the two equations is given by the product of the product of the two equations. Let's start by considering the quadratic equation:
>
> a = 1/2
> b = 2/3
> c = 3/4
> a = 

- **NUEVA**

> A quadratic equation has a quadratic equation, and a quadratic equation has a quadratic equation. The formula for the quadratic equation is:
>
> a^2 = 1^2
>
> Given that the quadratic equation is 1, we can plug this into the equation:
>
> a^2 = 1^2
>
> Taking the square root

**GRPO nuevo (columna extra)**

- **NUEVA**

> A quadratic equation has a quadratic equation, and a quadratic equation has a quadratic equation. The formula for the quadratic equation is:
>
> a^2 = 1^2
>
> Given that the quadratic equation is 1, we can plug this into the equation:
>
> a^2 = 1^2
>
> Taking the square root

#### P9. `The main causes of the First World War were`

**BASE**

- **ANTERIOR**

>  the war on the United States, and the Second World War.
> The Second World War was a period of the Cold War, and the United States was a period of the Cold War.
> The Second World War was a period of the Cold War.
> The Second World War was a period of

- **NUEVA**

>  the wars of the 1910’s and the 1920’s. The war was a war of aggression, and the war was a war of aggression. The war was a war of aggression. The war was a war of aggression. The war was a war of

**SFT**

- **ANTERIOR**

> The First World War was a brutal and brutal war that had been fought for decades. The first World War was fought in the United States, Canada, and Europe, where the United States had been fighting for the past 10 years. The Second World War, which was fought in the United States, Canada, and Europe, saw the rise of

- **NUEVA**

> The main causes of the First World War were
>
> The main causes of the First World War were:
>
> 1. The First World War was a major cause of the First World War, with the First World War and the First World War.
> 2. The First World War was a major cause of the First World War, with the First

**DPO**

- **ANTERIOR**

> The First World War was a brutal and brutal war that had been fought for decades. The first World War was fought in the United States, Canada, and Europe, where the United States had been fighting for the past 10 years. The Second World War, which was fought in the United States, Canada, and Europe, saw the rise of

- **NUEVA**

> The first World War was a significant threat of the First World War, which is a significant threat of the First World War. The primary causes of the First World War are the rise and fall of the first World War, and the second World War was the last year.
>
> The first World War was a significant threat of the First World War,

**GRPO nuevo (columna extra)**

- **NUEVA**

> The primary causes of the First World War are the following causes:
>
> The First World War (12) is the primary cause of the First World War (12) and the second World War (12).
>
> The primary causes of the First World War are the same as the first World War (12), which is the

#### P10. `def fibonacci(n):`

**BASE**

- **ANTERIOR**

>
>
> $$
> \begin{bmatrix}
>
> \begin{bmatrix}
>
> \begin{bmatrix}
>
> \begin{bmatrix}
>
> \begin{bmatrix}
>
> \begin{bmatrix}
>
> \begin{bmatrix}
>
>

- **NUEVA**

>
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fibonacci(n):
>
> def fib

**SFT**

- **ANTERIOR**

> The Fibonacci sequence is a fundamental concept in mathematics that is intimately connected to the Fibonacci sequence. The sequence consists of two parts: the first part of the sequence and the second part of the sequence. The first part of the sequence is the first part of the sequence, which is the second part of the sequence. The second part of the sequence

- **NUEVA**

> The fibonacci of a fibonacci is a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences that are a sequence of Fibonacci sequences

**DPO**

- **ANTERIOR**

> The Fibonacci sequence is a fundamental concept in mathematics that is intimately connected to the Fibonacci sequence. The sequence consists of two parts: the first part of the sequence and the second part of the sequence. The first part of the sequence is the first part of the sequence, which is the second part of the sequence. The second part of the sequence

- **NUEVA**

> n = 10
>
> n = 10
>
> So, the Fibonacci is 10.
> Answer: 10

**GRPO nuevo (columna extra)**

- **NUEVA**

> n = 2n
>
> where n is the number of n.
>
> If n = 2n, then n = 2n.
>
> So, n = 2n.
>
> Therefore, n = 2n.
> Answer: 2

#### P11. `Q: What is the largest planet in the solar system?`

**BASE**

- **ANTERIOR**

>
> A: The largest planet in the solar system is the sun.
> B: The sun is the sun that is the sun.
> C: The sun is the sun that is the sun.
> D: The sun is the sun that is the sun.
> E: The sun is the

- **NUEVA**

>
> A: The Earth is the largest planet in the solar system. It is the largest planet in the solar system. It is the largest planet in the solar system. It is the largest planet in the solar system. It is the largest planet in the solar system. It is the largest planet in

**SFT**

- **ANTERIOR**

> The largest planet in the solar system is the Sun. It is a gas, gas, and gas, and it is a gas. The largest planet in the solar system is the Sun.

- **NUEVA**

> The largest planet in the solar system is the largest planet in the solar system. It is a massive planet that is composed of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions of millions

**DPO**

- **ANTERIOR**

> The largest planet in the solar system is the Sun. It is a gas, gas, and gas, and it is a gas. The largest planet in the solar system is the Sun, which is a gas, gas, and gas.

- **NUEVA**

> The largest planet in solar system is the largest planet that is a planet. The largest planet is the largest planet, and the largest planet is the largest planet. The largest planet is the largest planet, and the largest planet is the largest planet.
>
> The largest planet is the largest planet, which is the largest planet. The largest planet is the

**GRPO nuevo (columna extra)**

- **NUEVA**

> The largest planet in the solar system is the largest planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a planet that is a

#### P12. `A:`

**BASE**

- **ANTERIOR**

>  1995-1996
> - 1995-1996
> - 1995-1996
> - 1995-1996
> - 1995-1996
> -

- **NUEVA**

>
>
> The first step in the process of creating a new set of data is to create a new set of data that is not only a new set of data, but also a new set of data that is not only a new set of data, but also a new set of data that is not

**SFT**

- **ANTERIOR**

> A: The answer is: "A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A

- **NUEVA**

> A:

**DPO**

- **ANTERIOR**

> A: The answer is: "A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A: A

- **NUEVA**

> A:
>
> 1. **Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's Friend's

**GRPO nuevo (columna extra)**

- **NUEVA**

> A: 1000000000000000000000000000000000000000000000000000000000000000000

### Temperatura 0.8

#### P1. `The water cycle is the process by which water`

**BASE**

- **ANTERIOR**

>  flows through the plants and animals to survive. The water cycle is divided into two parts: the primary and secondary cycle, the second of which is the main cycle. The primary cycle, the secondary cycle, is the initial cycle, the third of which is the primary cycle. The primary cycle, the secondary cycle, is the transition part of the cycle

- **NUEVA**

>  is transformed into nutrients for body cells. The water is then absorbed, which is then pumped into the body. The process requires energy stored in the body and in the tissues, resulting in the formation of new life.
> The water cycle starts with the absorption of water by the body. Water is then absorbed and carried by the body; it is then

**SFT**

- **ANTERIOR**

> The water cycle is a crucial process by which water is transported into rivers, lakes, and other waters. This process involves a series of processes that occur in water bodies, such as the oceans, rivers, lakes, and oceans.
>
> The water cycle begins with the release of water from the oceans, where it travels through the oceans, into rivers

- **NUEVA**

> The water Cycle is a process that breaks down the cycle into smaller subproblems. During this cycle, the water cycle begins as water flows through the oceans. At the same time, water is replenished, ready to absorb the light and debris from the oceans. This process occurs when the oceans reach the oceans, so it cools from the oceans. This

**DPO**

- **ANTERIOR**

> The water cycle is a crucial process by which water is released into the atmosphere through evaporation, condensation, and condensation. This process typically consists of water vapor from the atmosphere surrounding the living organisms, such as plants, algae, and water bodies.
>
> Here's a brief overview of the water cycle:
>
> 1. Temperature inside the water cycle
>

- **NUEVA**

> The water cycle is water / (water cycle / water cycle)
>
> The water cycle is the water cycle and the water cycle with water, and water is the water cycle around it. The water cycle is the water cycle and the water cycle is the water cycle.
>
> The water cycle is the water cycle in 20000

**GRPO nuevo (columna extra)**

- **NUEVA**

> The water cycle is the process by which water is in water. Since the water cycle is the process by which water is changing, which can be caused by the water cycle of water (water) in water, the water cycle should be replaced by the water cycle.
>
> The water cycle has the water cycle. This cycle means that the water cycle

#### P2. `Photosynthesis is the process that plants use to`

**BASE**

- **ANTERIOR**

>  produce and develop plants. Photosynthesis is often used to identify and manage plants, but this process is not a solution. Photosynthesis is one of the more popular methods for organic cultivation.
> Photochemical processes are an effective tool for plant growth to help plants. Photosynthesis is the process of capturing and producing plants. Photosynthesis is a process where plants

- **NUEVA**

>  produce energy. It is the process of growing plants as we know it.
> Photosynthesis is the process that allows plants to produce energy without a food source. Photosynthesis works by breaking the rules of photosynthesis to produce a energy we use for energy.
> Photosynthesis is the process by which plants use energy to produce energy.
> Photosynthesis produces energy

**SFT**

- **ANTERIOR**

> Photosynthesis is a biochemical process by which plants are introduced to convert light energy from the sun into energy from the earth. This process, referred to as photolysis, occurs when plants are unable to convert light energy from the sun into a chemical energy. The chemical energy released by the living plants in plants is used to convert sunlight into other forms such as

- **NUEVA**

> Photosynthesis is a process that takes place when plants combine, and the process begins with sunlight and leaves, making it an essential pigment for this process. This process begins with producing ATP, a precursor to ATP, which serves as a catalyst for ATP synthesis, energy synthesis, and ATP synthesis. ATP, a potent pigment found in chloroplasts, converts it

**DPO**

- **ANTERIOR**

> Photosynthesis is a reaction by plant cells, typically referred to as chloroplasts. These chloroplasts are responsible for light and sound generation, releasing carbon dioxide and carbon dioxide into the atmosphere. These organic molecules are used to create a metabolic state in the form of energy, oxygen, or sunlight.
>
> Photosynthesis is a process that converts sunlight into heat

- **NUEVA**

> Photosynthesis is the process that plants use can produce sunlight of sunlight, which is a greenhouse gas emissions. The solution is a continuous improvement to reduce the energy production of sunlight's sunlight, and water is produced by photosynthesis, particularly fossil gas emissions. This process uses a photosynthesis to absorb sunlight and reduces the waste that sunlight is particularly efficient for large-scale

**GRPO nuevo (columna extra)**

- **NUEVA**

> Photosynthesis is a space that has a greenhouse gas emissions of greenhouse gas emissions, including greenhouse gas emissions, greenhouse gas emissions, and water dioxide. It has a greenhouse gas emissions of greenhouse gas emissions and oxygen, making plants are rapidly changing the production of plants into the environment.

#### P3. `The French Revolution began in 1789 when`

**BASE**

- **ANTERIOR**

>  France became a colony of France. It ended in 1786 and the British began building a new army on the French.
> The French Empire was a powerful military system and it was also a massive force that would shape the European empire, resulting in the establishment of European powers in 1781.
> Following Napoleon Bonaparte's defeat

- **NUEVA**

>  the French Revolution swept across France. The French Revolution was a moment of dramatic change, a turning point for the country and for France. The French Revolution brought the French Revolution out of French control. It was a decisive moment in history. And it played a vital role in the American Revolution. However, it was also a turning point in American politics as

**SFT**

- **ANTERIOR**

> The French Revolution began in 1789 with the revolution in the French Revolution, also known as the "Motions Revolution." The revolution saw a significant shift in power in terms of politics, culture, and politics. The French Revolution saw significant gains in the economy, government, and everyday lives of the French people.
>
> The revolution,

- **NUEVA**

> The French Revolution started in 1789 when

**DPO**

- **ANTERIOR**

> The French Revolution began in 1789 with the defeat of Napoleon Bonaparte in his conquest of France. He sought to establish a colony in the countryside of France, particularly in the region of the French countryside. The French Revolution, with its power in 1789, established a centralized government that would govern the colony of France, from

- **NUEVA**

> To find the French Revolution began in 1789 when the French Revolution began the French Revolution began, you simply add the French Revolution's first step to the French Revolution's French Revolution's second step:
>
> 1789 (French Revolution's French Revolution's French Revolution's French Revolution's French Revolution's French Revolution's French Revolution's

**GRPO nuevo (columna extra)**

- **NUEVA**

> 3789 - 1789 = 356
> Answer: 356

#### P4. `The capital of France is`

**BASE**

- **ANTERIOR**

>  the French capital of France. The French capital was the largest of French capital, and it was owned by the country of France at the time of its founding in 1491.
> The French capital of France is the capital of France. The capital is the largest of the whole country of France.
> The French capital of France is the

- **NUEVA**

>  located in the Mediterranean Sea, and its capital city, the capital de la Monde. The capital of the country is located 11 miles southwest of the capital city of France.
> Racial and ecological conditions
> The population of La Monde in 2007 was 86,323,000 (2

**SFT**

- **ANTERIOR**

> France is a city known for its vibrant culture, rich natural beauty, and unique cultural experiences. At its core, it is home to iconic landmarks such as the Sistine Chapel, Notre-Dame Cathedral, and Notre-Dame Cathedral, which serve as natural cultural landmarks for the residents. 
>
> 1. The Sistine Chapel, located in

- **NUEVA**

> The capital of France is Paris. It is a famous art that is known for its rich history, famous for its iconic architecture, and the vibrant city of Paris. The city boasts a unique blend of history, culture, and cuisine, known for its stunning architecture, charming neighborhoods, and stunning views.
>
> Paris is also a popular and iconic place

**DPO**

- **ANTERIOR**

> Bien sûr, la l'être de la résistance. Étienne d'être de la résistance est dém to the country of France. His arrival in France, often referred to as la résistance, was one of the most turbulent and brutal events in the world.
>
> In 1

- **NUEVA**

> The capital of France is 160 dollars. This means the capital of France is 160 + 140 = 160 dollars.
>
> The capital of France is 21 dollars, so the total cost for the France is 160 dollars * 21 dollars/text = 34

**GRPO nuevo (columna extra)**

- **NUEVA**

> The capital of France is 104 kilometers and is 124 kilometers. To find the capital, we need to calculate the total distance and then add the two amounts together.
>
> 104 kilometers (dart) + 124 kilometers (couch) = 136 kilometers
> 124 kilometers (

#### P5. `In physics, Newton's second law states that`

**BASE**

- **ANTERIOR**

>  the energy of an electron can be calculated by the energy of the electron in the electron in any field that is studied at the moment.
> For example, the electron is considered "the electron of a field." It can be said to be a proton that is mass oriented like an electron from the electron in electrons, so the electron is not considered to

- **NUEVA**

>  the gravitational field acts on the material as it changes form. This is because space is always subjected to gravitational attraction. This is known as the law of gravitation. Newton's theory of gravitation states that the gravitational field is constant.
>
> ## 1. A pendulum
>
> • Newton's Second Law states that the force of gravity is equal

**SFT**

- **ANTERIOR**

> In physics, we can apply the laws of motion to represent Newton's first law. First, we observe that Newton's second law states that Newton's second law states that the third law states that the sum of the lengths of the two sides of Newton's second law equals the sum of the lengths of the reciprocals of the third and third sides of

- **NUEVA**

> In physics, Newton's first law states that if two laws are obtained, then the corresponding laws of physics are given.

**DPO**

- **ANTERIOR**

> In physics, we can apply the laws of motion to explain the behavior of certain objects:
>
> 1. Newton's second law: This is the first law of motion that states that if a object grows and then changes. 
>
> 2. Newton's second law: This law states that if a object loses or regains a certain property, then

- **NUEVA**

> In physics, if the laws of the first law are (a, b, c,, or a, b, c), they are always the same in both fields. If the laws of the first law are 2 units (a, b, c), the first law will be (a + b, c), and the third law will

**GRPO nuevo (columna extra)**

- **NUEVA**

> If the two law states that the second law states that the second law states that a 2 law, then the third law states that a 2 law, "x" law is defined because it does not affect its length, but it does not provide any information about the second law. The first law states that if a two law is equal to

#### P6. `Albert Einstein was born in`

**BASE**

- **ANTERIOR**

>  1822 in New York. His father, George Einstein, and his father, Joseph Einstein, both grew up in New York and grew up to be a very influential physicist.
> The first family of mathematicians is James Clerk Maxwell, born in 1821 in New York. He lived in a small town in New York in

- **NUEVA**

>  1859, and was an important figure in many fields including astronomy, astronomy, and astronomy. His theories were based on the theory of electromagnetism. He was born on the same day, in the city of Zurich, and was buried in a cemetery in the town of Vienna, Austria. The family moved to the city in 1

**SFT**

- **ANTERIOR**

> Albert Einstein was born in the United States in 1641 to James Madison, a American physicist and educator. He was born in the US on August 1641, in the United States of America, and later moved to the United States of America. He was born on November 16, 1641

- **NUEVA**

> Albert Einstein was born in February 1999 and had been a master physicist who discovered the importance of the principle of the principle of the principles of the principles of the laws of the law.

**DPO**

- **ANTERIOR**

> Albert Einstein was born in the United States in 1641 to James Madison, a physicist who is widely regarded as the father of the first atomic force. He was a physicist who developed the first laws of physics and his observations of black holes and black holes. He is considered the father of a new field of study, known as the

- **NUEVA**

> A mathematical concept, also known as a "me" statement. The formula "me" is a mathematical concept, often denoted as "me" or "mak" as a symbol of the sum of the numbers, denoted as "s" = 1.
>
> The mathematical concept is a system of mathematical concepts, which states the same concept

**GRPO nuevo (columna extra)**

- **NUEVA**

> Albert Einstein was born in 13 years to be born in 13 years. If he was born in 17 years, then he was born in 13 + 17 = 25 years.
> Answer: 25

#### P7. `The mitochondria is the organelle that`

**BASE**

- **ANTERIOR**

>  separates the mitochondria from the rest of the rest of a cell. ATP is a key key to building tissues, and the mitochondria is a critical part of the cell.
> The mitochondria are the heart’s own power and are responsible for the power of oxygen in all living beings. It is an essential part of our daily lives.
> In other words

- **NUEVA**

>  causes energy to enter the mitochondria. In other words, mitochondria are an organelle that functions as a transport unit. The mitochondria are the building blocks of the cell and are the cells that keep cells alive in the body. The mitochondria also help store energy to help us move into the cells.
> There are two main types of mitochondria. One is the

**SFT**

- **ANTERIOR**

> The mitochondria are tiny, green nuclei in the mitochondria located in the mitochondria, which are white matter in the nucleus of the mitochondria. They can be thought of as a "dead or dead" nuclei in the mitochondria, and they can be thought of as part of some of the cellular divisions in the mitochondria.
>
> In our mitochondria, mitochondria are a

- **NUEVA**

> The mitochondria are a organelle that is primarily composed of glucose, which provides oxygen, glucose, and oxygen for the cells of the Cells.

**DPO**

- **ANTERIOR**

> The mitochondria are tiny, green nuclei in the mitochondria located in the mitochondria, which are long-lived groups that are responsible for storing and regulating the chemical reactions of the mitochondria. In the mitochondria, these molecules are separated and split into a complex matrix called dendrites that are arranged in pairs of stacked regions. These dendrites help to regulate the expression of

- **NUEVA**

> The mitochondria is the organelle that includes the cardiovascular conditions, which is not a primary part of the protein and the overall muscle. The cellelle is a primary part of the production of the computer, particularly in the production of the cellelle and the cardiovascular system, and their overall muscle is often associated with the cardiovascular condition.
>
> In the cell

**GRPO nuevo (columna extra)**

- **NUEVA**

> The mitochondria is the bodyelle that has a right me to do. It's a bit of an integer.

#### P8. `To solve a quadratic equation, you can`

**BASE**

- **ANTERIOR**

>  find the quadratic equation and subtract the quadratic equation and subtract the quadratic equation. Once the quadratic equation is written, the equation of linear equations and quadratic equations is written in the following code.
> The quadratic equation is written in the following code.
> - The quadratic equation is written in the following code.
> - The quadratic equation is written in the following

- **NUEVA**

>  write it as a function $$f(x)$$ that decomposes in and over the interval $$m = \int(y-z)^{-1}\pi ^{n} \int\infty^{-1}\pi ^{n} \int\infty^{-1}\pi ^{n} \int\inf

**SFT**

- **ANTERIOR**

> The quadratic equation is given by 2x + 3xy1 = m*x^2 with 1 = m - 1. To solve this, we'll use the chain rule, which states that if we have a quadratic equation, then the result of the chain rule is given by:
>
> a = 2x + 

- **NUEVA**

> To solve for a quadratic equation, we need to isolate the equation by substitution, which is a more suitable solution in your case. Substituting the equation into the quadratic equation gives us the quadratic equation = -2 - 3 - 7 - 3 - 7. Now, we can solve this equation using a substitution.
>
> First,

**DPO**

- **ANTERIOR**

> Here's a quadratic equation with a quadratic equation:
>
> In = 16
> The quadratic system can be written as P = ∫(1 + 16 + 16) * ∫(1 + 16 + 16) * ∫(1 + 16 + 16) * �

- **NUEVA**

> To find the quadratic equation, we can use the fact that two of the four independent sides (a/a), or a positive integer (a) are the right side of the quadratic equation. The sum of the two numbers is the sum of the two numbers.
>
> Let's denote the other two numbers as x and y, where x is

**GRPO nuevo (columna extra)**

- **NUEVA**

> A quadratic equation has an equation with n = 1, where n = 1 and n = -1. This is a possible combination of the formula:
>
> n = n + 1 - 1
>
> Where:
> - n is the number of terms.
> - n is the number of terms that are not (in this

#### P9. `The main causes of the First World War were`

**BASE**

- **ANTERIOR**

>  the spread of the deadly disease of the US. This was the cause of the first World War I event, which in 1956, resulted in the deaths of the first World War I. The Second World War II event in the United States started in 2011 causing the war on the White line. The Second World War

- **NUEVA**

>  political upheavals caused by a war against the Allies. The Allies also had a lot to do with the war over the war. They were not interested in the war. The war was an ongoing war and they were not interested in war over the war.
> The First World War was primarily a war against the powers to which it was fought.

**SFT**

- **ANTERIOR**

> The Second World War fought in Europe in 1918, in the United States of America, as the first three wars fought in Europe, from 1915 to 1919. The war had been divided into several key fronts, including World War I, fought in 1919, and the Second World

- **NUEVA**

> The first World War (I was), also known as the Second World War (I was) was a series of events that led to the First World War. The event was first December 198th-, and the first World War period was 21992. The event was one of the most popular events in the world

**DPO**

- **ANTERIOR**

> The Second World War fought in Europe in 1919, where the Allied Powers sought to secure a major force against the Allied Powers. The German forces, led by Adolf Hitler, were fighting against Germany against Germany and France, which was in the fall of the Allies.
>
> Leaving Germany in 1919, Germany attacked

- **NUEVA**

> The most widespread economic crisis is a significant economic stability in the economy. To find the economic stability, we need to find the economic stability of the second World War. The economic instability is often referred to as a financial stability, which means a economic stability is significant financial stability, and it's estimated to be the trade of its economic stability.
>
>

**GRPO nuevo (columna extra)**

- **NUEVA**

> The longest War started by a few of them in the United States and over the years of year. The longest War is in the International States, and it is that the first century and the time it took to pass a year. The second term is the third term, so it is the second term, and it is the third term, making it

#### P10. `def fibonacci(n):`

**BASE**

- **ANTERIOR**

>  A 19-bit-diameter-polymer-based 19-bit-diameter-polymer-based 19-bit-diameter-polymer (n=0.003500112202222222222122222122

- **NUEVA**

>
>         return fibonacci(n), int (n)
>
> return fibonacci(n, n);
>
> //Flower length of Fibonacci sequence.
> if (f)(f) is set at m.
> return fibonacci(n)
>
> ## Solution:
>
> First, let’s import the NumPy array. This

**SFT**

- **ANTERIOR**

> This problem can be approached by analyzing the behavior of a sequence of terms, which is given by the expression fibonacci(n-1). In this case, we are looking to find a pattern in the progression of the sequence. 
>
> Notice that the sum of the terms is the sum of the terms of the sequence itself, with each term represented

- **NUEVA**

> 1. In order to extract the required elements, break down the process into manageable parts. We can start with the first term, where the first term is a multiple of a previous term.
>
> 2. Next, establish a term when n is an integer such that 10^2 * 10^2 * 10^

**DPO**

- **ANTERIOR**

> This problem can be approached by recalling the pattern of a Fibonacci sequence. The Fibonacci sequence is defined as a sequence of numbers modulo n, where a is an integer. 
>
> In the Fibonacci sequence, a and n are distinct numbers, which can be found by considering the two factors: the number of characters (a and b)

- **NUEVA**

> The Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fibonacci Fib

**GRPO nuevo (columna extra)**

- **NUEVA**

>  Fibonacci = n[2, 4])
> The Fibonacci is n = 4, which is a prime number that is a multiple of 2.
>
> A prime number is 2, and this is a prime number that is a multiple of 2. If we use the factorization of 2, we can calculate the

#### P11. `Q: What is the largest planet in the solar system?`

**BASE**

- **ANTERIOR**

>
> A: Well, the Solar System is built on a solid base material called a solar panels (solar panels) which are a small part of the solar panel. Solar panels are made of solar panels and are made of a range of materials called materials.
> : Solar panels are installed in the solar panels of solar panels and can be installed in various

- **NUEVA**

>
> A: The Earth is divided into 123 sub-systems. The Earth rotates 1,000 times every second. It is divided into four groups: the Sun, the Moon, the Sun and the Moon. These five zones are subdivided into four smaller ones, and the outermost one, namely the Sun. The Earth also

**SFT**

- **ANTERIOR**

> The largest planet in the solar system is probably the Eiffel Tower, also known as the Earth Eiffel Tower. Its tallest city in the solar system is Paris, located roughly 26 kilometers deep, and is located at a distance of around 20 kilometers.

- **NUEVA**

> The largest planet in the solar system is the largest planet in the solar system. It is a massive planet composed of millions of billions of billions of billion stars in an energy-rich star, making it a star-shaped star that can be formed from millions of years of light on the planet.
>
> The largest planet in the solar system consists of

**DPO**

- **ANTERIOR**

> The largest planet in the solar system is hydrogen.

- **NUEVA**

> The largest planet in solar system is 3600 seconds.
> Answer: 3600

**GRPO nuevo (columna extra)**

- **NUEVA**

> The largest planet is a number that itself is a two-dimensional space of solar system. It's a way of producing solar system and is to produce the sun on the solar system.
>
> The solar system means that when it's installed, it's a solar system of solar system systems, which allows solar systems to produce the sun on the solar

#### P12. `A:`

**BASE**

- **ANTERIOR**

>  The Case of The House of Representatives
> When the House of Representatives Committee was finally appointed to have its first congressional report on 2017, it was prepared to be ready to announce that we should be invited to see the hearings. The House of Representatives committee was ordered to act on the resolution of the House of Representatives Committee and bring the hearings

- **NUEVA**

>  The two primary goals for students in this chapter are to develop the foundation of vocabulary skills and encourage the students to read vocabulary in the next stage of their school year.
> B: Each of the twelve students in each of the four classes will be assigned a task that they must complete at school. Assign each group to a different task and share the task

**SFT**

- **ANTERIOR**

> The phrase "A: Well-Being and Having Love" is a great way to convey your love and connection to both people, but it's a bit off the charts for the emotional resonance of this phrase. Consider giving your words a rich, immersive narrative and use it to create a positive and empathetic connection.
>
> For example, "In The

- **NUEVA**

> A:

**DPO**

- **ANTERIOR**

> Your sentence is a good starting point. It's great to help you clarify the idea and provide a clear direction to it. Here's a revised version:
>
> A: The idea behind the idea of a "common sense," "common sense," or "common sense" is to describe a sense of shared understanding and unity.
>
> I made

- **NUEVA**

> """"""""""," one """ "which is a """"""""""""""""""" """"""""""""""""""""""""""""""""

**GRPO nuevo (columna extra)**

- **NUEVA**

> A: "The Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great World Great GreatGreat Great Great Great Great Great Great GreatGreat Great World Great Great Great Great Great Great Great Great GreatGreat Great GreatGreat Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great Great

## Conteos (manual)

Conteo manual de 12 respuestas por celda. Criterios:

- **Repetición evidente**: la misma secuencia de 6 o más palabras aparece dos veces en la respuesta, o un mismo token se repite en un bucle de 3 o más veces seguidas (criterio añadido para salidas degeneradas). Contrastado con un detector automático de 6-gramas: coincidió en 11 de 14 series. En las otras tres, BASE anterior a 0.8 y DPO nueva a 0 se ajustaron a 6 y 10 porque la repetición sí cumple con el criterio al normalizar guiones y signos; DPO nueva a 0.8 se mantiene en 7 porque su repetición es de comillas sin palabras, que el detector no ve.
- **Error factual claro**: solo se evalúan las cuatro preguntas con respuesta de referencia (P4 capital de Francia = París; P5 segunda ley de Newton; P6 año de nacimiento de Einstein = 1879; P11 planeta más grande = Júpiter). Cuenta si la respuesta afirma explícitamente un valor, objeto o ley incorrectos. Respuestas circulares o truncadas no cuentan.
- **Responde al tema**: la respuesta menciona el asunto de la pregunta. P12 (`A:`) no define tema, así que no cuenta en ninguna celda.

| Etapa | Temp. | Repetición anterior | Repetición nueva | Error factual anterior | Error factual nueva | Responde al tema anterior | Responde al tema nueva |
|---|---|---|---|---|---|---|---|
| BASE | 0 | 12 | 11 | 2 | 3 | 10 | 11 |
| BASE | 0.8 | 6 | 1 | 1 | 2 | 9 | 10 |
| SFT | 0 | 11 | 7 | 4 | 2 | 11 | 11 |
| SFT | 0.8 | 3 | 1 | 4 | 2 | 11 | 10 |
| DPO | 0 | 11 | 10 | 4 | 3 | 11 | 11 |
| DPO | 0.8 | 1 | 7 | 3 | 3 | 11 | 10 |
| GRPO (solo nueva, extra) | 0 | no aplica | 7 | no aplica | 3 | no aplica | 10 |
| GRPO (solo nueva, extra) | 0.8 | no aplica | 7 | no aplica | 3 | no aplica | 10 |

Longitud medida (tokens, no conteo manual): ninguna respuesta BASE termina antes del tope. En SFT, las respuestas que terminan antes de 70 tokens (parada por token de fin de turno) son 2 de 12 en la anterior a temperatura 0 y 5 de 12 en la nueva; a temperatura 0.8, 1 de 12 y 5 de 12. Respuestas con cálculo aritmético o la cadena `Answer:` (lectura manual): cero en las seis series anteriores, según búsqueda de la cadena `answer:` en `comparacion_etapas.txt`; diez en las nuevas (DPO t0 P4 y P10; DPO t0.8 P4 y P11; GRPO t0 P3, P4 y P10; GRPO t0.8 P3, P4 y P6).

## Diferencias observadas

Medido (conteos de arriba):

- A temperatura 0.8 la repetición baja con el modelo nuevo en BASE (6 a 1) y en SFT (3 a 1), pero sube en DPO (1 a 7). Ejemplo de DPO nueva a 0.8, P1: "The water cycle is the water cycle and the water cycle is the water cycle."
- A temperatura 0 la repetición baja en SFT (11 a 7) y apenas cambia en DPO (11 a 10) y BASE (12 a 11).
- Errores factuales en las cuatro preguntas verificables: SFT baja de 4 a 2 a ambas temperaturas. Caso más claro: a temperatura 0, P4, la anterior responde "The capital of France is Étienne" y la nueva "The capital of France is Paris.". En cambio, DPO nueva genera cifras sin sentido para la capital ("The capital of France is 1000 meters", a temperatura 0; "160 dollars", a 0.8).
- Formato de cálculo: las etapas nuevas de DPO y GRPO responden a preguntas de texto con aritmética y `Answer:` (10 respuestas en total, ninguna en las series anteriores). Ejemplos: GRPO a 0.8, P6 "Albert Einstein was born in 13 years ... 13 + 17 = 25 years. Answer: 25"; DPO a 0.8, P11 "The largest planet in solar system is 3600 seconds. Answer: 3600".
- Longitud: SFT nueva termina antes del tope en 5 de 12 respuestas a ambas temperaturas, frente a 2 (temperatura 0) y 1 (temperatura 0.8) de la anterior. Ejemplo: SFT nueva a temperatura 0, P12 (`A:`), produce solo "A:" y se detiene tras 2 tokens.
- Código y P12: en P10 (`def fibonacci(n):`) la salida de BASE nueva a temperatura 0 repite la línea "def fibonacci(n):", mientras que la anterior repite bloques LaTeX. Ambas fallan; ninguna continúa código útil.
- Tema: en ambos modelos la respuesta menciona el asunto en 9 a 11 de 12 casos según la etapa, sin diferencia clara entre modelos.

Interpretación (no medida):

- El formato de cálculo en DPO y GRPO sugiere que las etapas con trazas de razonamiento y GRPO, centradas en matemáticas, empujan las respuestas hacia cálculos incluso en preguntas de texto. Para comprobarlo haría falta una prueba de control con preguntas sin cálculo, y evaluar el checkpoint `sft-reasoning.pt`, que no se usó aquí.
- Con 12 preguntas y una sola semilla por celda, diferencias de 1 o 2 respuestas no son fiables. Solo las diferencias grandes (por ejemplo, repetición de DPO a 0.8 o formato de cálculo) merecen atención.
