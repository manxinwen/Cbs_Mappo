Journal of Marine Science and Engineering
MDPI

Article Multi-Objective Dynamic Path Planning with Multi-Agent Deep Reinforcement Learning
Mengxue Tao, Qiang Li* and Junxi Yu
Navigation College, Dalian Maritime University, Dalian 116026, China; freya@dlmu.edu.cn (M.T.); yigang_tech@163.com (J.Y.)
* Correspondence:

Received: 24 September 2024 Revised: 16 December 2024 Accepted: 23 December 2024 Published: 27 December 2024
Citation: Tao, M.; Li, Q.; Yu, J. Multi-Objective Dynamic Path Planning with Multi-Agent Deep Reinforcement Learning. J. Mar. Sci. Eng. 2025, 13, 20
Copyright: (c) 2024 by the authors.
Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license
J. Mar. Sci. Eng. 2025, 13, 20
https://doi.org/10.3390/jmse13010020

Abstract: Multi-agent reinforcement learning (MARL) is characterized by its simple structure and strong adaptability, which has led to its widespread application in the field of path planning. To address the challenge of optimal path planning for mobile agent clusters in uncertain environments, a multi-objective dynamic path planning model (MODPP) based on multi-agent deep reinforcement learning (MADRL) has been proposed. This model is suitable for complex, unstable task environments characterized by dimensionality explosion and offers scalability. The approach consists of two components: an action evaluation module and an action decision module, utilizing a centralized training with decentralized execution (CTDE) training architecture. During the training process, agents within the cluster learn cooperative strategies while being able to communicate with one another. Consequently, they can navigate through task environments without communication, achieving collision-free paths that optimize multiple sub-objectives globally, minimizing time, distance, and overall costs associated with turning. Furthermore, in real-task execution, agents acting as mobile entities can perform real-time obstacle avoidance. Finally, based on the OpenAI Gym platform, environments such as simple multi-objective environment and complex multi-objective environment were designed to analyze the rationality and effectiveness of the multi-objective dynamic path planning through minimum cost and collision risk assessments. Additionally, the impact of reward function configuration on agent strategies was analyzed.

Keywords: multi-agent reinforcement learning; multi-objective dynamic path planning; swarm intelligence

1. Introduction

Multi-objective dynamic path planning is a typical task in the research of collaborative technologies for intelligent unmanned swarms [1], aimed at solving the problem of optimizing paths for mobile entities, such as robots, vehicles, aircraft, and microsatellite clusters, in uncertain environments. For instance, in automated warehousing systems, numerous Automated Guided Vehicles (AGV) with different functions work in concert to achieve efficient system operation [2]. In the design of large-scale integrated circuits, path planning techniques are frequently employed to reduce both routing time and space usage [3]. Currently, path planning technologies are widely applied in high-tech fields such as autonomous driving, logistics distribution, communication wiring, and semiconductor manufacturing. As these fields increasingly integrate path planning technologies, the complexity of the scenarios has grown, prompting many enterprises to initiate research on multi-objective dynamic path planning.

Traditional multi-objective dynamic path planning algorithms encounter several significant challenges. Firstly, they suffer from high computational complexity. Exact methods, such as Dynamic Programming (DP) and Mixed Integer Programming (MIP), search for optimal solutions across the entire solution space; however, their NP-hardness leads to a substantial increase in the task state space [4]. Although approximate methods, including heuristic, meta-heuristic, and machine learning techniques, can strike a balance between computational workload and decision quality, their adaptability is considerably constrained by the uncertainties of dynamic environments and the potential lack of available prior knowledge about these environments. In recent years, deep reinforcement learning (DRL) has emerged as a promising approach due to its simple structure and strong scalability. The introduction of the Deep Q-Network DQN algorithm by Google's DeepMind team in 2015 [5], as published in Nature, ignited considerable interest in both theoretical and applied research within the field of DRL. The real-time action decision-making capabilities of agents under reinforcement learning (RL) methods offer a natural advantage for coping with complex and dynamic environments. In practice, mobile swarms acting as agents can develop "self-organizing and adaptive" swarm intelligence. For instance, the U.S. Navy's LOCUST program has successfully realized data sharing and autonomous collaboration within drone swarms, facilitating rapid deployment, autonomous flight, and teamwork to accomplish tasks such as reconnaissance and targeted strikes [6]. Yang presents a multirobot path planning approach that utilizes a Deep Q-Network (DQN) algorithm based on deep reinforcement learning to enhance the efficiency of robotic navigation [7]. The paper by Pan investigates a path planning algorithm for mobile robots that leverages reinforcement learning techniques to improve navigation performance [8].

In the research direction of cooperative strategies within multi-agent reinforcement learning [6], traditional concepts and work pertaining to agent cooperation in multi-agent system (MAS) are generally integrated with DRL methodologies, thereby extending them into multi-agent deep reinforcement learning (MADRL) tasks. PRIMAL was the first to apply multi-agent reinforcement learning to the multi-agent path planning problem, accelerating training through the introduction of the behavior cloning algorithm, ODrM*, which emulates planning results [9,10]. Han addressed the multi-UAV target allocation and path planning problem when the number of UAVs equals the number of target points, utilizing the MADDPG algorithm based on a centralized training with decentralized execution (CTDE) framework [1,11]. Zhu surveys deep reinforcement learning approaches for mobile robot navigation, detailing their methodologies, performance metrics, and potential applications [12]. Pei presents an improved Dyna-Q algorithm designed to enhance mobile robot path planning in unknown dynamic environments [13]. Kim introduces TRC (Trust Region Conditional Value at Risk), a framework for ensuring safety in reinforcement learning through risk-sensitive policy optimization [14]. Tang discusses a learning-based approach for coordinating multi-robot systems in planar coverage tasks, focusing on enhancing efficiency and effectiveness in worker-station configurations [15]. Sivaranjani proposes an artificial potential field integrated deep Q-network algorithm for mobile robot path prediction, aiming to enhance navigation performance in dynamic environments [16]. In Jiang's work, Lifelong Multi-Agent Path Finding (LMAPF) extends the Multi-Agent Path Finding (MAPF) problem by continuously assigning new goals to agents [17].

Furthermore, by integrating prior paths with obstacle avoidance navigation, a hybrid algorithm for reinforcement learning model design has been gradually developed using the PPO algorithm, also based on the CTDE framework, achieving promising results [18]. Extensive experimental results have demonstrated that policy gradient-based reinforcement learning algorithms can effectively handle continuous action spaces by directly outputting probability distributions over action spaces. For instance, Wu enhanced the DDPG algorithm by incorporating a delayed update strategy [19], which significantly improved obstacle avoidance performance for a single UAV in complex environments. Conversely, value function-based reinforcement learning algorithms, such as DQN, offer greater stability. Consequently, combining these two approaches within the Actor-Critic architecture has established itself as a mainstream algorithm framework in DRL. Actor-Critic is a popular reinforcement learning architecture that combines two main components: the actor and the critic. The actor is responsible for selecting actions based on the current policy, while the critic evaluates the actions taken by the actor by estimating the value function. This dual structure allows the actor to improve its policy based on feedback from the critic, thus enabling more efficient learning. A notable example is AlphaGo's move network, which defeated Lee Sedol [20]; it predicts or samples the next move based on the current board state, while the value network estimates the board's value by assessing the current state and determining the win/loss probability. These components, along with a Fast Rollout module, create a cohesive system designed for optimal performance.

To address this, a multi-objective dynamic path planning method based on multi-agent reinforcement learning is proposed in this paper. This method comprehensively considers factors such as encounters among multiple agents, collision avoidance, and cost reduction. The planned global path for the unmanned swarm achieves optimal completion of multiple sub-goals of the task. The contributions of this study are as follows:

1. A multi-objective dynamic path planning model (MODPP) based on multi-agent deep reinforcement learning (MADRL) has been proposed. This model is suitable for complex, unstable task environments characterized by dimensionality explosion and offers scalability. The approach consists of two components: an action evaluation module and an action decision module.

2. The approach consists of two components: an action evaluation module and an action decision module, utilizing a centralized training with decentralized execution (CTDE) training architecture. During the training process, agents within the cluster learn cooperative strategies while being able to communicate with one another. Consequently, they can navigate in task environments without communication, achieving collision-free paths that optimize multiple sub-goals globally, minimizing time, distance, and overall costs associated with turning. Furthermore, in real-task execution, agents acting as mobile entities can perform real-time obstacle avoidance.

3. Finally, environments labeled as simple multi-objective and complex multi-objective were designed to analyze the rationality and effectiveness of multi-objective dynamic path planning from the perspectives of minimizing costs and collision risks. Additionally, the impact of the reward function configuration on the strategies of the agents was analyzed.

The remainder of this paper is organized as follows: Section 2 describes the design concepts and framework of the model. Section 3 details the multi-objective dynamic path planning approach based on multi-agent reinforcement learning. Section 4 presents validation and case studies. Section 5 provides conclusions and outlines future research directions.

2. Methods

2.1. The Framework of MADRL Based MODPP Method

The multi-objective dynamic path planning based on MADRL can be conceptualized as a sequential decision-making process [22]. In this framework, mobile agents do not focus on the quality of past decisions; rather, they concentrate on whether current action decisions can maximize the efficiency of future global path planning tasks. This entails that all mobile entities within the task environment can plan and navigate without collisions while minimizing the combined costs related to time, distance, and turns. This process exemplifies a typical Markov Decision Process (MDP) [23,24].

To address the complexities of a dynamically changing task environment at every moment, the problem is decomposed. Traditional methods for solving path planning tasks, which involve calculating a complete path based on requirements and then executing it as a static process, are transformed into a serialized decision-making process where each agent independently determines its actions at each step, accelerating or decelerating in a given direction or remaining stationary. Building on this approach, a MADRL-based multi-objective dynamic path planning model is designed. During this process, the mobile entities, acting as agents, continuously update the state information of the environment through their interactions with it. Based on the cooperative strategies learned during the initial centralized training phase, they take optimal actions for path planning.

In Figure 1, the mobile agents observe and acquire environmental states from the task environment. During the task execution phase, agent $i$ is limited to obtaining local observational information $O_{ti}$ about the environment at each moment, which includes its own speed and position, the locations of each target point it needs to reach, the obstacles it needs to avoid, and the positional offsets of other agents relative to itself. Consequently, this local environmental state information is encoded and input into the agent's action decision module. This module outputs appropriate actions based on the local state information, which are then executed by the agent's control system to navigate toward the planned waypoints.

To ensure effective decision-making capabilities, the agent relies on extensive, targeted training of its action decision module conducted in the preliminary phase. This method employs a CTDE approach, wherein all information within the environment is shared at the multi-agent level during the initial training phase. Agents can leverage the global state information $O_{ti}$ of the environment for learning and training. Compared to the local observational information $O_{ti}$ during task execution, the global observational information includes the action information $a_{ti}$ of other agents, the action reward values $r_{ti}$ calculated by the reward system after each agent executes an action, and the updated environmental state information for the next round. The reward system's mechanism considers factors such as task completion degree, safety distance, and collision penalties comprehensively.

Figure 1 illustrates the fundamental framework of this model. The specific neural network architecture of the method, along with the data transformation and interpretation processes during the transfer of each element in the system, as well as the inputs, outputs, decision points, and process flows, are described in detail in Section 3 of this paper.

2.2. The Proposed CTDE-Based MADRL Method

Based on the centralized training with decentralized execution (CTDE) framework, the multi-objective dynamic path planning process is first conceptualized as a Markov Decision Process (MDP) and then further refined into a multi-agent reinforcement learning task.

2.2.1. Modeling of the MODPP Method

In the task environment, each agent interacts with the surroundings, obtaining local observations that encompass the environmental states and the statuses of other agents. Subsequently, each agent selects actions based on the strategies learned through training. The actions undertaken by the agents are assigned corresponding reward values based on a predefined reward function. As illustrated in Figure 2, the environment consists of multiple agents, target points, and obstacles. Initially, all agents must train the neural networks associated with their action evaluation and decision-making modules to update network parameters and thereby learn effective action strategies. With extensive and targeted training, agents that cannot communicate with one another gradually acquire collaborative strategies, exhibiting "self-organizing and adaptive" swarm intelligence in response to the complexities of the task environment. Ultimately, the action decisions made by all agents based on their learned strategies enable the maximization of efficiency in completing the multi-objective dynamic path planning task, ensuring that all mobile entities navigate collision-free while minimizing the total costs of time, distance, and directional changes required for their paths.

The path planning process satisfying the aforementioned properties is abstracted into a reinforcement learning task represented as a quintuple $\langle S, A, P, R, \gamma \rangle$ within the Markov Game framework [22]. This includes: the set of states $S = \{s_1, s_2, \ldots, s_t, s_{t+1}, \ldots\}$ representing the conditions under which the agents operate, the set of actions $A = \{a_1, \ldots, a_N\}$ available to the agents, the transition probabilities $P$ dictating the environmental state changes resulting from actions, the reward function $R$ specific to each agent, and the cumulative discount factor $\gamma \in [0,1]$ for the action rewards.

From the agents' perspective, each agent's local observations $o_i$ encompass partial information about the global state. Each agent learns a deterministic policy $\mu_i: o_i \to P(a_i)$ that maps its observations to a distribution over its action space. At any given time step $t$, an agent takes action based on its current environmental state $s_t \in S$ and receives a corresponding reward $r_t = R(s_t, a_t, s_{t+1})$. Conversely, from the perspective of the environment, as shown in Figure 3, upon receiving an agent's action, it transitions to a new state $s_{t+1}$ with a specified probability. In MDPs, the transition probabilities of the environment's states are determined by the action $a_t \in A$ taken by the agents at that moment, as well as the environmental states both before and after those actions.

According to the Markov property inherent in MDPs, agents are required to ignore all historical information preceding the current time step $t$ during their interactions with the environment. Hence, the optimization objective $G_t$ of this multi-agent reinforcement learning task is to maximize the expected cumulative reward obtainable from the current time step $t$ state $s_t$ until the termination of the future environment cycle, expressed as:

$$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \ldots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$$

2.2.2. State Representation

In consideration of the path planning requirements, a region surrounding the agent, defined as an area 100 times the agent's volume, is designated as the agent's action and observation space. Let $D$ denote the Experience replay buffer, which records all experience tuples $e_t = (x_t, a_{t1}, \ldots, a_{tN}, r_{t1}, \ldots, r_{tN}, x_{t+1})$ of the agents at each time step $t$. This buffer captures the interaction data of the agent with the environment. The environmental state $x_t := [o_{t1}, \ldots, o_{tN}]^T$ observed at time step $t$ is documented, and based on its observations $o_{ti}$, the agent executes actions $a_{ti}$ as dictated by its action decision module. The agent subsequently receives a reward $r_{ti}$ from the environment, resulting in a transition to a new state $x_{t+1}$ at the following time step $t+1$. The environmental information $o_{ti}$ observed by the agent at time step $t$ includes the agent's velocity $vel_{ti}$, position $pos_{ti}$, the positional offsets $des\_pos\_offset_{ti}$ of all target points relative to the agent, and the positional offsets $other\_pos\_offset_{ti}$ of other agents concerning the current agent. All information is concatenated into a one-dimensional array, allowing the local environmental state information observed by the agent $i$ at time step $t$ to be represented as $o_{ti} = [vel_{ti}, pos_{ti}, des\_pos\_offset_{ti}, other\_pos\_offset_{ti}]$.

In addition, $t_P$ denotes the total duration of the observation memory, and the data stored into $D$ at time step $t$ is ultimately represented as follows:

$$D(t) = [e_t, e_{t-1}, \ldots, e_{t-t_P}]$$

where:
$$e_t = (x_t, a_{t1}, \cdots, a_{tN}, r_{t1}, \cdots, r_{tN}, x_{t+1})$$
$$x_t = [o_{t1}, \cdots, o_{tN}]^T$$
$$o_{ti} = [vel_{ti}, pos_{ti}, des\_pos\_offset_{ti}, other\_pos\_offset_{ti}]$$

2.2.3. Action Space

The process of multi-target dynamic path planning involves a sequential decision-making process in which the agent autonomously determines each action, such as accelerating, decelerating, or remaining stationary in a specified direction. The action space encompasses the collection of all possible action decisions that the agent may take in response to varying situations during this process.

In this environment, the position coordinates of the agents are denoted by $(x_i(t), y_i(t))$, which comprises two dimensions $x_i(t)$ and $y_i(t)$, with the dimensional value represented as $dim_{pos} = 2$. The action decision module of the model outputs an action decision defined as a one-dimensional action vector, $[\alpha_0, \alpha_1, \alpha_2, \alpha_3, \alpha_4]$, with a length of $dim_{pos} \times 2 + 1$. The output action decision values follow a discrete distribution, $K = (a_0, a_1, \ldots, a_4)$, where $a_i \in [0,1]$ represents the $P(action = i)$, satisfying the condition $\sum_{i=0}^{4} a_i = 1$. The differences between the second and third elements, as well as the fourth and fifth elements of the action vector represent the "thrust" exerted to change the agent's position along the $x_i(t)$ and $y_i(t)$ dimensions. This thrust vector is denoted as $PF$, expressed mathematically as:

$$\begin{cases} pushingForce_x += \alpha_1 - \alpha_2 \\ pushingForce_y += \alpha_3 - \alpha_4 \end{cases}$$

Additionally, the first element $\alpha_0$ of the action vector is designated to represent the option of not executing any action [23].

Subsequently, by performing calculations, the new acceleration $acc_{i,t+1}(x), acc_{i,t+1}(y)$, velocity $vel_{i,t+1}(x), vel_{i,t+1}(y)$ and new position $(x_i(t+1), y_i(t+1))$ of the agent $i$ in both dimensions after executing the action decision at time step $t$ are obtained, as shown in Figure 4:

$$\begin{cases} acc_{i,t+1}(x) = \frac{pushingForce_x}{mass} \\ acc_{i,t+1}(y) = \frac{pushingForce_y}{mass} \\ vel_{i,t+1}(x) += (\frac{acc_{i,t+1}(x)}{mass}) \cdot dt \\ vel_{i,t+1}(y) += (\frac{acc_{i,t+1}(y)}{mass}) \cdot dt \\ (x_i(t+1), y_i(t+1)) = (x_i(t), y_i(t)) + (vel_{i,t+1}(x), vel_{i,t+1}(y)) \cdot dt \end{cases}$$

Based on training and practical requirements, it is necessary to ensure that the discrete distribution, denoted as $action \sim K$, is differentiable. To accomplish this, the reparameterization trick is employed by introducing a reparameterization factor $g_i$ that samples noise from $\text{Gumbel}(0,1)$. Consequently, the sampling process can be expressed as follows [24]:

$$y_i = \frac{\exp((\log a_i + g_i)/\tau)}{\sum_{j=1}^{k} \exp((\log a_j + g_j)/\tau)}, \quad i = 1, \ldots, k$$

By calculating $z = \arg\max_i y_i$ the discrete values, these values approximate the results of discrete sampling ($action \sim K$), thereby $y$ naturally incorporating gradients concerning the agent's actions.

2.2.4. Reward Function

The reward function $r_t = R(s_t, a_t, s_{t+1})$ serves as the feedback signal obtained from the environment following the agent's action. It primarily characterizes the quality of the actions taken by the agent and assesses the effectiveness of the agent's decision-making process. In the context of multi-agent path planning, one of the key challenges is encouraging each agent to act more selflessly or collaboratively. From an individual perspective, this often entails enabling agents to learn to sacrifice immediate rewards to maximize overall task returns. In the realm of multi-agent reinforcement learning, this issue is referred to as a social dilemma, which is evidently present in multi-agent path planning scenarios [25,26].

The optimization objective of the model is to maximize the cumulative expected return, thereby ensuring that the efficiency of future global path planning tasks is at its highest. The aim is to navigate along collision-free paths while achieving global optimality for multiple sub-goals, which entails minimizing the time required, shortening the distance traveled, and reducing the total cost associated with turning. Consequently, in this task, any movement of the agent before reaching its destination incurs a slight negative penalty $R^{movement\ penalty}$, where $R^{movement\ penalty}$ is defined as the negative of the total distance from the current position of the agents to their respective nearest target points at the current time.

$$R_i^{movement\ penalty} = \sum_{i=1}^{N} k(-d_i)$$

In addition, to prevent the agent from engaging in illegal, reckless, or dangerous behaviors in an attempt to complete tasks as quickly as possible—such as positioning itself dangerously close to obstacles, which would increase the probability of collisions between the agent and the obstacles—a significant negative penalty is imposed when collisions occur between the agent and environmental obstacles or other agents. Prior to this, a proximity penalty $R^{proximity\ penalty}_i$ is implemented when the distance between agents or between an agent and an obstacle decreases, providing an early warning for the agent's potential dangerous behaviors. It is noteworthy that this penalty is determined by the distance between the two parties: the closer they are, the greater the penalty imposed. The effective range of $R^{proximity\ penalty}_i$ is denoted as the safe distance, which can be set according to the specific safety requirements of the task at hand, as shown in Figure 5.

To enable agents to learn cooperative strategies, a uniform reward is assigned to all agents, as expressed in the following equation. Here, $E_i$ represents the initial reward obtained by each agent based on the reward function. The total reward is computed by summing the individual rewards of all agents and dividing by the number of agents $n$ engaged in tasks within the environment. The resulting $r_i$ indicates the reward value assigned to each agent. Additionally, a penalty factor $r_i$ is incorporated to account for the distance traveled by the agents before reaching their goal sites.

$$\begin{cases} R_i^{movement\ penalty} = \sum_{i=1}^{N} k(-d_i) \\ E_i = R_i^{movement\ penalty} + R_i^{collision\ penalty} + R_i^{proximity\ penalty} \\ r_i = \frac{\sum_{i=1}^{N} E_i}{n} \end{cases}$$

Through multiple iterations of training, the configuration of the reward function effectively reduces the probability of collisions and close proximity among agents and obstacles. This enables agents to learn effective cooperation strategies: agents are more likely to select target points that are nearest to them and entail the lowest turning costs. Additionally, the setup encourages all agents to avoid circuitous routes, thereby minimizing the likelihood of turns during their movement and facilitating rapid approach to their goal sites.

3. Implementation of This Method: Training and Decision Planning

3.1. Framework

The strategies of each agent in a multi-agent environment evolve continuously through training and learning [27,28]. In certain task scenarios, explicit communication channels for cooperative interaction among agents are often absent. For instance, in a scenario where an underwater robot swarm is dispersed to execute tasks, two significant challenges arise: first, the establishment of stable broadband wireless communication channels among the robots is problematic; second, from the perspective of each underwater robot, the constantly changing environment is unstable, hindering the applicability of experience replay techniques for learning and training agent policies.

To address these issues, a Centralized Training and Decentralized Execution (CTDE) approach is employed, which is well-suited for high-dimensional, complex, and non-stationary task environments, providing scalability. This method consists of two components: the action evaluation module and the action decision module, as illustrated in Figure 5. During the training phase, the action evaluation modules of all agents are unified within a central processing unit, with the training and updating of these modules coordinated by a central controller. This arrangement reduces the influence of the learning and upgrading strategies of other agents on any individual agent, allowing the environment faced by each agent to be perceived as stable under known information.

Initially, agents are trained in an environment where all information is shared. Agents can utilize all environmental information, including the action information of other agents, the reward values computed by the reward system after each action execution, and the updated environmental state information for the next iteration, to inform their training. As extensive, targeted training progresses, agents gradually learn cooperative strategies, exhibiting "self-organization" and "self-adaptation" as a form of collective intelligence in complex task environments.

Once the training phase concludes, agents can begin executing actual tasks. During the task execution phase, as agents cannot communicate with each other, the state information available to them is limited to local environmental states. Agents rely on the strategies learned during the training phase and utilize this local state information to make action decisions.

As illustrated in Figure 6, the model architecture implementing the centralized training with decentralized execution (CTDE) approach is presented. The figure primarily depicts the early training phase of the model, where multiple agents learn to maximize cumulative rewards through action execution within the same environment.

The action evaluation module of each agent is responsible for assessing the quality of its actions. All action evaluation modules are centralized in a single control unit, which coordinates the learning and training processes of the multiple agents, ensuring their collaborative functioning. Additionally, each agent possesses its own action decision module that selects actions $a_{ti}$ based on the current environmental observation $o_{ti}$. The actions taken by each agent, along with the environmental feedback—including rewards $r_{ti}$ and the next state $o_{t+1,i}$—are stored in their respective buffers. Ultimately, the experiences collected in the buffers of all agents are consolidated into a shared replay buffer $D$, allowing agents to learn from the experiences of others. Optimizer is employed to update the agents' policies or value functions by processing the data within the buffers, with the agents' network parameters being regularly updated. The entire system learns through interactions between the agents and the environment, where agents refine their decision-making strategies by experimenting with various actions and observing the outcomes. The CTDE architecture facilitates the collaboration of agents in complex environments to achieve shared objectives.

3.2. Training

During the model training process, both the action planning and action evaluation modules are fitted using neural networks, with a replay buffer mechanism employed for training the deep networks of the model. Each module is equipped with a target network, whose parameters are periodically copied from the respective module's network parameters. By randomly generating various environmental conditions, agents are encouraged to thoroughly explore different states within the environment during the training process [6]. The initial environment is updated by dynamically modifying the positions, states, or other attributes of the objects within it to reflect real-time changes. After significant alterations occur, redefinition of the environment as the current state.

The input to the action evaluation module consists of the environmental state $S$ at the time step $t$, at each time step $t$, deterministic states are defined, which includes the observation information $x_t = [o_{t1}, \ldots, o_{tN}]^T$ of all agents and the action information $a_{t1}, \ldots, a_{tN}$ executed by them. State attributes encompass the characteristics that define the current state of the system, including position, velocity, and target state. These attributes are utilized to describe the present condition of the agent or system. By jointly estimating the state $s$ of the agents and their corresponding actions $a$, the action-state value function $Q(s,a)$ can be obtained:

$$Q_{\pi}(s,a) = \mathbb{E}[G_t | S_t = s, A_t = a] = \mathbb{E}\left[\sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \Big| S_t = s, A_t = a\right]$$

The agents utilize a deterministic policy $\mu$, represented by $Q_i^{\mu}$, which indicates the evaluation results of the action evaluation module for the actions taken by the agents. The action-state value function $Q(s,a)$ signifies the expected return from executing action $a$ in state $S$. Consequently, the gradient of the expected return feedback from the action decision module for the currently learned policy is expressed in Equation (9):

$$\nabla_{\theta_i} J(\mu_i) = \mathbb{E}_{x,a \sim D}[\nabla_{\theta_i} \mu_i(a_i | o_i) \nabla_{a_i} Q_i^{\mu}(x, a_1, \cdots, a_N) |_{a_i = \mu_i(o_i)}]$$

From the above equation, it can be inferred that during the training process, the action evaluation module assesses the value of the agent's action decisions, denoted as $Q_i^{\mu}$. This value is used to compute the gradient of the objective function for the agent's action decision module's policy $\mu$. The network parameters of the action decision module are then updated in the direction of this gradient.

Since each agent's policy is learned independently, the reward feedback for each agent can also be designed according to the specific requirements of the task. In this study, to foster cooperative strategies among the agent group, it is essential that all agents receive identical rewards. The variable $r_i$ represents the reward feedback value obtained by agent $i$. The loss function for the centralized action-value function $Q_i^{\mu}$ is expressed in Equation (10):

$$L(\theta_i) = \mathbb{E}_{x,a,r,x'}[(Q_i^{\mu}(x, a_1, \cdots, a_N) - y_i)^2]$$

where $y_i = r_i + \gamma Q_i^{\overline{\mu}}(x', a_1', \cdots, a_N') |_{a_i' = \overline{\mu}_i(o_i)}$

As illustrated in Figure 7, to enhance the robustness and scalability of the trained agents, the model training process is conducted in a dynamic environment that encourages agents to thoroughly explore various states within the training environment. The trained model serves as the agent's strategy. During the training of the deep network, an experience replay mechanism (replay buffer) is utilized to facilitate model training. The training process for the multi-objective dynamic path planning (MODPP) algorithm is illustrated in Figure 6. Initially, the environment is initialized according to the task, and the action decision module along with its network parameters are randomly initialized. The interaction data $e_t = (x_t, a_{t1}, \ldots, a_{tN}, r_{t1}, \ldots, r_{tN}, x_{t+1})$ between agent $i$ and the environment at each time step is stored in the replay buffer, which records the actions taken by each agent in response to the environmental states and the corresponding rewards. Each record $x_t = [o_{t1}, \ldots, o_{tN}]^T$ captures the observed state information $o_{ti}$ at a given time, the actions executed by the agents, and the resultant rewards leading to a transition of the environment into a new state $x_{t+1}$.

During training, a fixed number of random experiences are sampled from the replay buffer for learning, and the network parameters are updated at regular intervals. The fixed number of experiences extracted is denoted as $(x, a_1, \ldots, a_N, r_1, \ldots, r_N, x_{t+1})$, the actions executed by each agent in environmental state $x$ is denoted as $(a_1, \ldots, a_N)$, the obtained rewards are denoted as $(r_1, \ldots, r_N)$, and the new state after the actions are executed is denoted as $x'$. Once a sufficient number of experiences are stored in the replay buffer, the model's framework training begins. A large volume of experiences $(x, a_1, \ldots, a_N, r_1, \ldots, r_N, x')$ is sampled from the replay buffer, as illustrated in the diagram.

The first step involves inputting the environmental state information and joint action values $(a_1, \ldots, a_N)$ into the action evaluation module networks of each agent to compute the values $Q_i^{\mu}(x, a_1, \ldots, a_N)$.

In the second step, the environmental state information $x' = (o_1', \ldots, o_N')$ at the next time step is input into the target network of each agent $i$ action decision module, predicting the next action $a_i' = \overline{\mu}(o_i')$ to be executed based on the current policy $\mu_i$. The joint action values to be executed at the next time step are denoted as $\overline{\mu}(x')$.

In the third step, the predicted joint action values $\mu(x')$ are input into the target network of the action evaluation module. Combined with the reward feedback $(r_1, \ldots, r_N)$ and the state information $x'$ at the next time step, the expected long-term returns $y$ for each agent are computed according to Formula (10).

In the fourth step, input $y$ to each agent's action decision module, along with the calculations $Q_i^{\mu}(x, a_1, \ldots, a_N)$ from step one, LOSS is utilized to update the action evaluation module based on Equation (10).

In the fifth step, new Q-values are estimated based on the updated action evaluation module, and the network parameters of each agent's action decision module are updated accordingly.

In the sixth step, the updated action decision module generates new action values for the agents based on the observed state of the new environment. These action values $a_i' = \mu_i(o_i')$ are then input into the agents' action modules to deduce the actions of the agents.

In the seventh step, the agents execute the new joint actions and update their positions, resulting in new environmental state information and reward feedback, which are stored as new experiences in the replay buffer.

Finally, a soft update method is employed to update the parameters of the target networks for each module of the agents. This training process is repeated until the predetermined maximum number of training cycles is reached.

3.3. Path Planning

The agents thoroughly explore various states within the training environment, and the resulting model serves as the agent's strategy. When the model is applied for path planning in actual tasks, the agents rely solely on their action decision module. They no longer require actions or observation information from other agents in the global environment. Instead, decisions for path planning can be made based solely on the actions and local environmental state information observed by the agents themselves. The specifics are outlined as follows:

(1) A local observation map centered around the agent is established for a region sized $10 \times 10$ units. Figure 6 illustrates the local observation map of the agent. The local map tensor is generated by encoding the agent's speed and position, the location offsets to each target point that must be reached within the task environment, the positions of obstacles to be avoided, and the relative positions of other agents concerning the agent's own position. The expression for this local map tensor $M_i$ is given by Equation (11):

$$M_i = [vel_{ti}, pos_{ti}, (x_i(t) - x_j(t), y_i(t) - y_j(t)), \ldots, (x_i(t) - x_{Gg}(t), y_i(t) - y_{Gg}(t)), \ldots]$$

(2) Subsequently, the agent inputs the observed local environmental state information into its action decision module. The first fully connected layer transforms the local map tensor $M_i$ into a fixed-length one-dimensional vector $e_i$. This vector $e_i$ is then fed into subsequent fully connected layers, with the activation function set to ReLU. Based on this local state information, the action decision module outputs an appropriate action, including speed, acceleration, steering angle, direction, etc.

(3) Finally, the actions are executed by the agent's control system, which takes the appropriate actions to navigate toward and reach the planned path points.

3.4. Implementation of the MODPP Method

The work presented in this paper was implemented in Python and trained on a computer equipped with an Intel Core i7-1165G7 @ 2.80GHz CPU and 16.0GB of RAM (Lenovo, Beijing, China). The training phase consumed 16 h, with an average iteration time of 43 s per training stage. The pseudocode for the training process is shown in Table 1. The experiments were conducted in the Multi-agent Particle Environment (MPE) based on OpenAI Gym [29,30], with modifications made to the movement model according to practical requirements. The training process encouraged agents to thoroughly explore different states within the training environment, resulting in a model that supports multi-agent cooperative strategies. The hyperparameters of algorithm is shown as Table 2.

Table 1. MODPP model training process.

Training Process of Multi-Objective Dynamic Path Planning Model
1. Initialize the environment with N agents, G goal site and B obstacles
2. Set replay buffer D
3. for episode = 1 to M do:
4. Initialize a random process N for action exploration
5. Receive initial state x
6. for t = 1 to max-episode-length do:
7. for each agent i, select action $a_i = \mu_i(o_i)$
8. Execute actions $(a_1, \ldots, a_N)$ and observe reward $(r_1, \ldots, r_N)$ and new state
9. Store $(x, a_1, \ldots, a_N, r_1, \ldots, r_N, x_{t+1})$ in replay buffer D
10. $x \leftarrow x'$
11. for agent i = 1 to N do:
12. Sample random mini-batch experiences $(x, a_1, \ldots, a_N, r_1, \ldots, r_N, x_{t+1})$ from D
13. Calculate $y = r_i + \gamma Q_i^{\overline{\mu}}(x', a_1', \ldots, a_N') |_{a_i' = \overline{\mu}_i(o_i)}$
14. Update action evaluation module network by $L(\theta_i) = \mathbb{E}_{x,a,r,x'}[(Q_i^{\mu}(x, a_1, \ldots, a_N) - y)^2]$
15. Update action decision module network by $\nabla_{\theta_i} J(\mu_i) = \mathbb{E}_{x,a \sim D}[\nabla_{\theta_i} \mu_i(a_i | o_i) \nabla_{a_i} Q_i^{\mu}(x, a_1, \ldots, a_N) |_{a_i = \mu_i(o_i)}]$
16. end for
17. end for
18. end for

Table 2. Neural network hyperparameter settings.

Parameter Names | Meaning of Parameters | Default Values
num-episodes | Number of episodes | 1,280,000
batch_size | The number of samples drawn at each time | 1024
lr | Learning rate of neural networks | 0.001
gamma | Discount factor of expected future returns | 0.99
num_units | Number of units in the mlp | 63

4. Tests and Results

To validate the decision-making, collaboration, and self-organization capabilities of multi-agent clusters in various dynamic environments, an environment was designed in which multiple agents are required to plan paths to reach multiple target points in the presence of one or more obstacles. It is noteworthy that there is no communication among the multi-agent clusters in any of the validation scenarios; each agent is unaware of the target point selected by other agents and does not know the actions that other agents will take in the next time step. Agents are limited to making calculations and decisions based on their limited observations. The environment is set with the positive direction along the x-axis to the right and the y-axis upward.

The experimental results are depicted in images that are classified into two categories based on their position: the left side shows the action paths of the agents, represented by dotted lines connecting the points traversed by the agents. This visualization aids in assessing the length of the paths traveled between each time step, highlighting the varying speeds of the agents at different moments. The right side of the images presents a simulation of the agents' actions, where the sizes of the circles representing the agents and obstacles are drawn to scale based on the actual settings in the experiment. This allows readers to intuitively observe the agents' movements, collisions, and interactions with the obstacles during the experiment.

4.1. Simulation and Result Analysis

4.1.1. Simple Multi-Objective Environment

In the simple multi-objective environment, the setup includes a static barrier and three goal sites. Three agents each select a goal site and plan a path from their initial positions to their respective goal site. The initial radius and position of the static barrier, the locations of each target site, and the initial radius and positions of the agents are detailed in Table 3.

Table 3. The position parameter of static obstacle SO, agents, and goal sites.

| No. | Barrier | Agent 0 | Agent 1 | Agent 2 | Goal Site 0 | Goal Site 1 | Goal Site 2 |
| Initial position | (-0.30, 0.25) | (-0.50, 0.55) | (-0.49, 0.97) | (0.78, -0.32) | (-0.24, -0.26) | (0.43, 0.98) | (0.18, -0.74) |
| radius | 0.13 | 0.09 | 0.09 | 0.09 | | | |

In the left images (a), (c), (e), and (g) of Figure 8, the yellow, purple, and green dotted lines represent the action paths of the three agents. In the right images (b), (d), (f), and (h), the yellow solid lines with hollow circles, as well as the purple and green dotted hollow circles, depict as the simulation of the agents' actions. The black numbers on the figures indicate the positions of the agents at that specific time step. Figure 9 illustrates the velocities of the agents in the x and y directions at the current time step, while Figure 10 presents the reward feedback values received by the multi-agent system from the environment at each time step.

In the simple multi-objective environment depicted above, each agent selects a target site that minimizes the total path length to reach three target sites based on the current observations of the environment. During the first four time steps, agent 1 identifies a target point in the upper part of the environment that is closer to its position, while the other two target points are nearer to the positions of the other agents. Additionally, there are no obstacles between agent 1 and its chosen target point. Consequently, agent 1 selects this target point and accelerates toward it. As shown in the action paths on the left side of Figure 8, the lengths of agent 1's path lines become longer from time step 0 to time step 8, indicating that agent 1 is traveling faster during this period and covering greater distances with each time step.

At this time, agent 0 and agent 2 begin moving toward two target points located in the lower part of the environment. To reduce detours, agent 0 approaches the obstacle while preparing to turn. Meanwhile, agent 2, considering the turn cost associated with agent 0, opts for a target point positioned higher in the lower region of the environment. At time step 8, agent 0 observes that agent 2 is closer to its selected target point and therefore chooses the remaining unselected target point to accelerate toward. Given that agent 1 and agent 2 are nearing their chosen target points and considering that the proximity of agent 2 to agent 0 poses a collision risk by time step 12, both agents begin to decelerate at time step 8. This is evident in the action trajectory diagram on the right side of Figure 8, where the trajectories of agent 1 and agent 2 become densely packed between time steps 8 and 22.

At time step 22, each agent reaches its selected target point, successfully completing the multi-objective dynamic path planning task through the model's cooperative strategies. As illustrated in Figure 10, the decisions made by each agent in the multi-agent cluster bring them progressively closer to their target sites, resulting in increasing environmental reward values.

4.1.2. Multi-Obstacle Environment

In the multi-obstacle environment, the setup includes three static barriers and three target sites. Each agent must select a target point and plan a path from its initial position to the target site. The initial radius and positions of the static barriers, as well as the locations of each target site and the initial radius and positions of the agents, are detailed in Table 4.

Table 4. The position parameter of static obstacle SO, agents and Goal sites.

| No. | Barrier 0 | Barrier 1 | Barrier 2 | Agent 0 | Agent 1 | Agent 2 | Goal Site 0 | Goal Site 1 | Goal Site 2 |
| Initial position | (0.17, 0.23) | (-0.42, 0.06) | (-0.14, 0.35) | (0.39, 0.01) | (0.93, -0.17) | (0.66, 0.04) | (-0.24, -0.26) | (0.43, 0.98) | (0.18, -0.74) |
| radius | 0.05 | 0.05 | 0.05 | 0.07 | 0.07 | 0.07 | | | |

In the left side of Figure 11 (a), (c), (e), (g), the yellow, purple, and green dashed lines represent the action paths of three agents. On the right side of Figure 11 (b), (d), (f), (h), the hollow circles with yellow solid lines, as well as the hollow dashed circles in purple and green, depict a simulation of the agents' actions, with the black numbers indicating the positions of the agents at each time step. Figure 12 (a), (b) illustrate the velocities of the agents in the x and y directions, respectively, while Figure 13 presents the environmental feedback reward values received by each agent at every time step.

As shown in Figure 11 (a), from time step 0 to time step 4, agent 1 accelerates toward the rightmost target point. Figure 12 indicates that agent 1 experiences significant acceleration in the y-direction during this period. Concurrently, agent 0 and agent 2 begin to accelerate toward the two leftmost target points. From time step 4 to time step 8, as illustrated in Figure 11 (c), agent 1 gradually reaches its selected target point. Observing that agent 1 has chosen the leftmost target site, agent 0 starts to turn towards the remaining target site. Due to agent 1 approaching barriers and entering the safe distance during time steps 5 and 8, it receives proximity penalties. Figure 13 illustrates fluctuations in the environmental rewards received by the agents during these time steps.

By time step 20 to time step 28, agent 0 reaches its target site, while agent 2 also begins to accelerate rapidly. Ultimately, by time step 28, each agent successfully reaches its designated target site. Throughout the operation, the multi-agent cluster navigates along the planned routes, avoiding multiple obstacles with minimal detours. The collaboration strategies implemented in the model facilitate the successful completion of the multi-target dynamic path planning task within this complex environment.

4.1.3. Complex Multi-Objective Environment

In the complex multi-objective environment, the difficulty of the task is significantly increased. The environment includes one barrier and four target sites, where four agents must select a target site each and plan a path from their initial positions to these target sites. Additionally, the agents are required to minimize the total distance, time, and turning costs. The initial radius and position of the static barrier in the environment, along with the positions of each target point and the initial radius and positions of each agent, are summarized in Table 5.

Table 5. The position parameter of static obstacle SO, agents, and goal sites.

| No. | Barrier | Agent 0 | Agent 1 | Agent 2 | Agent 3 | Goal site 0 | Goal site 1 | Goal site 2 | Goal site 3 |
| Initial position | (0.45, -0.31) | (0.36, 0.31) | (0.87, -0.57) | (-0.08, 0.44) | (-0.33, 0.24) | (-0.11, 0.90) | (0.30, -0.63) | (-0.66, -0.68) | (-0.26, 0.46) |
| radius | 0.11 | 0.07 | 0.07 | 0.07 | 0.07 | | | | |

In the left side of Figure 14 (a), (c), (e), (g), the yellow, purple, green, and red dashed lines represent the action paths of the four agents. On the right side of Figure 14 (b), (d), (f), (h), the hollow circles with yellow solid lines, as well as the hollow dashed circles in purple, green, and red, illustrate as a simulation of the agents' actions. The black numbers indicate the positions of the agents at each time step. Figure 15 (a), (b) show the variations in the agents' velocities in the x and y directions over time steps, while Figure 16 presents the environmental feedback reward values received by each agent at every time step.

The task involves completing a path planning assignment that includes four agents, with three of the goal sites situated in close proximity in the upper left corner of the environment. This clustering of goal sites increases the risk of collisions during the agents' movements, thereby raising the difficulty of the task. Initially, the two agents positioned in the upper left corner quickly opt to move toward the nearest goal site in that area. Notably, at time step 8, an agent located in the lower right corner begins to ascend. In response, the two agents in the upper left do not select the closest goal sites there; instead, they choose to head toward a higher goal site, thereby creating space and leaving the lower target point available for the ascending agent.

Despite these strategic decisions, the environment still presents a significant risk of collisions. As illustrated in Figure 12, during the transition from time step 3 to time step 4, Agent 1 comes alarmingly close to an obstacle. Consequently, Agent 1 decelerates in the negative direction along the x-axis to avoid a collision, followed by acceleration in the positive direction along the y-axis to bypass the obstacle. Simultaneously, Agent 2 is in close proximity to Agent 3, creating a potential collision risk. As shown in Figure 13, during this period, the agents are penalized for their proximity, resulting in a decline in the environmental rewards. Additionally, the images demonstrate that the agents adopt a cooperative strategy, sequentially adjusting their movements to reach their respective target points.

4.2. Result Analysis

The learning effectiveness of the algorithm is analyzed from two perspectives. First, the efficiency and convergence of our method are compared with three alternative approaches: the DDPG algorithm employing a single-agent method, a simplified version of the MODPP model referred to as MODPP-SPAR, and our method with a safe distance set to 0.027. The variation in mean episode reward during training is illustrated in Figure 17 (b)-(d). Second, as shown in Figure 17 (a), the learning outcomes of each algorithm are compared in the context of the multi-obstacle environment.

4.2.1. The Learning Efficiency

As illustrated in Figure 17 (b), the MODPP algorithm achieves a mean episode reward slightly higher than that of DDPG and other algorithms early in the training phase. During epochs from 30,000 to 80,000, the difference in performance between MODPP and DDPG becomes increasingly significant. Figure 17 (c), (d) demonstrate that, in the final training results, the reward obtained by MODPP for task execution is significantly higher than that of the DDPG algorithm. However, in Figure 17 (d), the reward from the method with a safety distance set to 0.027 temporarily surpasses that of MODPP. This dynamic occurs because, at this stage, MODPP attempts to train bolder movement strategies, leading to a short-term reduction in rewards. Conversely, the method with a safety distance of 0.027 is constrained by this limitation and cannot explore riskier strategies. Ultimately, MODPP acquires a more effective strategy, which stabilizes its reward at the highest level. Thus, it can be concluded that the proposed MODPP method demonstrates higher learning efficiency.

Like our method has the action decision module and action evaluation module, the DDPG algorithm also employs the actor-critic method as its foundational framework. However, unlike MODPP, DDPG utilizes a single-agent algorithm to address cooperative tasks in a multi-agent system. We also consider a simplified version of the MODPP model, referred to as the SPAR algorithm. In this algorithm, the reward function omits the negative feedback used to mitigate collision probabilities, thereby defining the constraints of the multi-target dynamic planning task. Additionally, our method, with a safe distance set to 0.027, in previous experiments, the safety distance of the environment was set to 0.017, is compared to evaluate the impact of using non-sparse transitional reward feedback on the agents' strategic behavior within the MODPP framework.

4.2.2. The Learning Result

The four algorithms were tested for 128,000 episodes in the multi-obstacle environment task, and the average results of task completions are presented in Figure 17 (a). Initially, the target point arrival rates were compared, with the last bar in Figure 15 (a) illustrating that agents utilizing the MODPP model achieved an average of 2.58 target points. However, when the safety distance is set to 0.027, the arrival rate decreases. Notably, as indicated in the second row of Figure 17 (a), the collision probability for the algorithm with a safety distance of 0.027 is minimized, while the required shortest path for task completion increases, as shown in the third row of the same figure. This leads to the conclusion that while increasing the model's safety distance can mitigate risks to some extent, it also results in decreased task completion efficiency and increased detour distances for the agents.

Moreover, our method outperforms others in terms of average reward obtained during path planning execution, with minimal collisions and the shortest average path length required for task completion. Therefore, this method is particularly suited for addressing multi-target dynamic path planning tasks, showcasing high-quality learning capabilities in complex environments.

5. Conclusions

The proposed MODPP method effectively addresses multi-objective dynamic path planning tasks in a dynamic manner. It comprehensively considers various factors to plan safe and efficient collision-free paths for intelligent unmanned clusters, ensuring that the completion of multiple sub-goals achieves overall optimality. The model employs a CTDE architecture, which mitigates issues related to dimensionality increase and environmental instability caused by complex tasks, thereby enhancing the method's scalability. During the execution of actual tasks, the intelligent agents, functioning as mobile entities, can perform real-time obstacle avoidance, providing auxiliary decision-making support for the safe navigation of the intelligent unmanned clusters.

Further research is required to address several shortcomings. First, the demonstrated intelligence and scalability of the proposed method do not imply that multi-agent reinforcement learning-based path planning algorithms will outperform traditional methods across all performance metrics. Additionally, while the decentralized execution framework offers advantages in dynamic environments, it inevitably increases the risk of collisions among agents. Therefore, future work could focus on designing hybrid approaches that integrate traditional methods with reinforcement learning, enabling intelligent unmanned fleets to make optimal decisions during passive navigation. Furthermore, the method should be validated and refined using data from practical application scenarios to enhance the model's real-world decision-making performance.

Author Contributions: Conceptualization, M.T. and Q.L.; Methodology, M.T. and Q.L.; Software, M.T. and Q.L.; Validation, M.T. and Q.L.; Formal analysis, M.T., Q.L. and J.Y.; Investigation, M.T., Q.L. and J.Y.; Resources, M.T., Q.L. and J.Y.; Data curation, M.T. and Q.L.; Writing-original draft, M.T., Q.L. and J.Y.; Writing-review & editing, M.T., Q.L. and J.Y.; Visualization, M.T. and Q.L.; Supervision, Q.L.; Project administration, Q.L. All authors have read and agreed to the published version of the manuscript.

Funding: This research was funded by the National Natural Science Foundation of China, grant number 52371359.

Institutional Review Board Statement: Not applicable.

Informed Consent Statement: Not applicable.

Data Availability Statement: The data presented in this study are available on request from the corresponding author.

Conflicts of Interest: The authors declare no conflicts of interest.

Nomenclature

| Symbol | Explanation |
| $O_{ti}$ | Local observation of the environment at time $t$ obtained by the agent $i$ |
| $a_{ti}$ | The action performed by agent $i$ at time step $t$ |
| $r_{ti}$ | The reward after the agent execute the action at time step $t$ |
| $\gamma$ | The cumulative discount factor for the action rewards, $\gamma \in [0,1]$ |
| $s_t$ | The environmental state of agent at time $t$ |
| $x_t$ | $x_t = [o_{t1} \ldots o_{tN}]^T$ records the local environment state information observed by all agents at time step $t$ |
| $vel_{ti}$ | The speed of the agent |
| $acc_{ti}$ | The acceleration of the agent |
| $pos_{ti}$ | The position of the agent |
| $\mu_i$ | The deterministic policy adopted by the agent $i$ |
| $\pi$ | The random policy adopted by the agent |
| $Q(s,a)$ | represent the expected return of the agent when executing an action $a$ in state $s$ |
| $\theta_i$ | The parametric representation of the policies of all agents |
| $\nabla_{\theta_i} J(\mu_i)$ | The gradient of the expected return feedback of the current learned policy provided by the agent's action decision module |
| $L(\theta_i)$ | The loss formula for the action-value function |
| $y_i$ | The expected long-term reward return of the agent taking a new action predicted in a new state |
| replay buffer $D$ | Shared experience buffer |
| $e_t$ | The interaction data between all agents and the environment at time step $t$, stored in the replay buffer $D$, $e_t = (x_t, a_{t1}, \cdots, a_{tN}, r_{t1}, \cdots, r_{tN}, x_{t+1})$ |

References

1. Qie, H.; Shi, D.; Shen, T.; Xu, X.; Li, Y.; Wang, L. Joint optimization of multi-UAV target assignment and path planning based on multi-agent reinforcement learning. IEEE Access 2019, 7, 146264-146272.

2. Guo, K.L.; Zhu, J. Multi AGV path planning in automated terminals based on multi agent system. Manuf. Autom. 2021, 43, 83-89. (In Chinese)

3. Liao, H.; Dong, Q.; Dong, X.; Zhang, W.; Zhang, W.; Qi, W.; Fallon, E.; Kara, L. International Design Engineering Technical Conferences and Computers and Information in Engineering Conference; American Society of Mechanical Engineers: New York, NY, USA, 2020; Volume 84003, p. V11AT11A002.

4. Li, J.-Q.; Pan, Q.-K.; Liang, Y.-C. An effective hybrid tabu search algorithm for multi-objective flexible job-shop scheduling problems. Comput. Ind. Eng. 2010, 59, 647-662.

5. Mnih, V.; Kavukcuoglu, K.; Silver, D.; Rusu, A.A.; Veness, J.; Bellemare, M.G.; Graves, A.; Riedmiller, M.; Fidjeland, A.K.; Ostrovski, G.; et al. Human-level control through deep reinforcement learning. Nature 2015, 518, 529-533.

6. Liu, W.; Ma, H.; Ding, Y.; Liu, H.; Ou, H.; Jiang, H. Research on Operational Capability and Countermeasures of the US UAV Swarm. In Man-Machine-Environment System Engineering: Proceedings of the 21st International Conference on MMESE: Commemorative Conference for the 110th Anniversary of Xuesen Qian's Birth and the 40th Anniversary of Founding of Man-Machine-Environment System Engineering 21, Beijing, China, 23-25 October 2021; Long, S., Dhillon, B.S., Eds.; Springer: Singapore, 2022; pp. 347-352.

7. Yang, Y.; Li, J.; Peng, L. Multi-robot path planning based on a deep reinforcement learning DQN algorithm. CAAI Trans. Intell. Technol. 2020, 5, 177-183.

8. Pan, G.; Xiang, Y.; Wang, X.; Yu, Z.; Zhou, X. Research on path planning algorithm of mobile robot based on reinforcement learning. Soft Comput. 2022, 26, 8961-8970.

9. Sartoretti, G.; Kerr, J.; Shi, Y.; Wagner, G.; Kumar, T.K.S.; Koenig, S.; Choset, H. PRIMAL: Pathfinding via Reinforcement and Imitation Multi-Agent Learning. IEEE Robot. Autom. Lett. 2019, 4, 2378-2385.

10. Ferner, C.; Wagner, G.; Choset, H. ODrM* optimal multirobot path planning in low dimensional search spaces. In Proceedings of the IEEE International Conference on Robotics and Automation, Karlsruhe, Germany, 6-10 May 2013; pp. 3854-3859.

11. Lowe, R.; Wu, Y.I.; Tamar, A.; Harb, J.; Pieter Abbeel, O.; Mordatch, I. Multi-agent actor-critic for mixed cooperative-competitive environments. In Advances in Neural Information Processing Systems; NeurIPS Proceedings: New Orleans, LA, USA, 2017; pp. 6379-6390.

12. Zhu, K.; Zhang, T. Deep reinforcement learning based mobile robot navigation: A review. Tsinghua Sci. Technol. 2021, 26, 674-691.

13. Pei, M.; An, H.; Liu, B.; Wang, C. An improved dyna-q algorithm for mobile robot path planning in unknown dynamic environment. IEEE Trans. Syst. Man Cybern. Syst. 2022, 52, 4415-4425.

14. Kim, D.; Oh, S. TRC: Trust region conditional value at risk for safe reinforcement learning. IEEE Robot. Autom. Lett. 2022, 7, 2621-2628.

15. Tang, J.T.; Gao, Y.; Lam, T.L. Learning to coordinate for a worker-station multi-robot system in planar coverage tasks. IEEE Robot. Autom. Lett. 2022, 7, 12315-12322.

16. Sivaranjani, A.; Vinod, B. Artificial potential field incorporated deep-Q-network algorithm for mobile robot path prediction. Intell. Autom. Soft Comput. 2023, 35, 1135-1150.

17. Jiang, H.; Zhang, Y.; Veerapaneni, R.; Li, J. Scaling Lifelong Multi-Agent Path Finding to More Realistic Settings: Research Challenges and Opportunities. In Proceedings of the International Symposium on Combinatorial Search, Vienna, Austria, 24 April 2024.

18. Meyer, E.; Heiberg, A.; Rasheed, A.; San, O. COLREG-Compliant Collision Avoidance for Unmanned Surface Vehicle Using Deep Reinforcement Learning. IEEE Access 2020, 8, 165344-165364.

19. Wu, R.; Gu, F.; Huang, J. A multi-critic deep deterministic policy gradient UAV path planning. In Proceedings of the 2020 16th International Conference on Computational Intelligence and Security (CIS), Guangxi, China, 27-30 November 2020; pp. 27-30.

20. Lillicrap, T.; Jonathan, J.; Hunt, A.; Pritzel, N.; Tom Erez, H.; Tassa, Y.; Silver, D.; Wierstra, D. Continuous Control with Deep Reinforcement Learning. Available online: https://www.semanticscholar.org/paper/Continuous-control-with-deep-reinforcement-learning-Lillicrap-Hunt/024006d4c2a89f7acacc6e4438d156525b60a98f (accessed on 9 September 2015).

21. Silver, D.; Huang, A.; Maddison, C.J.; Guez, A.; Sifre, L.; van den Driessche, G.; Schrittwieser, J.; Antonoglou, I.; Panneershelvam, V.; Lanctot, M.; et al. Mastering the game of Go with deep neural networks and tree search. Nature 2016, 529, 484-489.

22. Puterman, M.L. Markov Decision Processes: Discrete Stochastic Dynamic Programming; John Wiley & Sons: Hoboken, NJ, USA, 2014.

23. Otterlo, M.V.; Wiering, M. Reinforcement Learning and Markov Decision Processes; Springer: Berlin/Heidelberg, Germany, 2012; pp. 3-42.

24. Muller, T.; McWilliams, B.; Rousselle, F.; Gross, M.; Novak, J. Neural importance sampling. ACM Trans. Graph. (ToG) 2016, 38, 1-19.

25. Shoham, Y.; Leyton-Brown, K. Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations; Cambridge University Press: Cambridge, UK, 2008.

26. Sartoretti, G.; Wu, Y.; Paivine, W.; Kumar, T.S.; Koenig, S.; Choset, H. Distributed reinforcement learning for multirobot decentralized collective construction. In Distributed Autonomous Robotic Systems; Springer: Berlin/Heidelberg, Germany, 2019; pp. 35-49.

27. Hernandez-Leal, P.; Kartal, B.; Taylor, M.E. A survey and critique of multiagent deep reinforcement learning. Auton. Agents Multi-Agent Syst. 2019, 33, 750-797.

28. Tampuu, A.; Matiisen, T.; Kodelja, D.; Kuzovkin, I.; Korjus, K.; Aru, J.; Aru, J.; Vicente, R. Multiagent cooperation and competition with deep reinforcement learning. PLoS ONE 2017, 12, e0172395.

29. MPE. Available online: https://github.com/Farama-Foundation/PettingZoo (accessed on 24 July 2024).

30. PettingZoo Documentation. Available online: https://pettingzoo.farama.org/environments/mpe/ (accessed on 24 July 2024).

Disclaimer/Publisher's Note: The statements, opinions and data contained in all publications are solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting from any ideas, methods, instructions or products referred to in the article.