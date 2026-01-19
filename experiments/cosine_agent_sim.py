import pandas as pd
from tqdm import tqdm
from mesa import Model, Agent
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector
from mesa.space import SingleGrid
import random
import numpy as np
import multiprocessing
import time
import os

def compute_S(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="S")
def compute_E(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="E")
def compute_I(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="I")
def compute_R(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="R")
def compute_INT(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="INT")

class SmartPhoneAgent(Agent):
    """
    スマートフォンエージェントのクラス
    """
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.state = "S"  # 状態を初期化
        self.latency_timer = 0
        self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        self.movement_mode = None  # 移動モードを初期化
        self.movement_timer = 0  # 移動タイマーを初期化
        self.infecting_agent = None  # 感染エージェントを初期化
        self.is_initial_infected = False #　初期感染者フラグ
        self.hotspot_score = 0.0

    def calculate_hotspot_score(self):
        """
        ホットスポットスコアの計算
        """
        neighbors = self.model.grid.get_cell_list_contents(self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False))
        if not neighbors:
            self.hotspot_score = 0.0
            return
        v_agent = np.array(self.direction)
        norm_agent = np.linalg.norm(v_agent)
        if norm_agent == 0:
            self.hotspot_score = 0.0
            return
        similarity_scores = []
        for neighbor in neighbors:
            v_neighbor = np.array(neighbor.direction)
            norm_neighbor = np.linalg.norm(v_neighbor)
            if norm_neighbor == 0:
                continue
            dot_product = np.dot(v_agent, v_neighbor)
            similarity = dot_product / (norm_agent * norm_neighbor)
            similarity_scores.append(similarity)
        if similarity_scores:
            self.hotspot_score = np.mean(similarity_scores)
        else:
            self.hotspot_score = 0.0

    def move(self):
        """
        エージェントの移動メソッド
        """
        is_in_hotspot = self.hotspot_score > self.model.hotspot_threshold
        # エージェントの移動方法を選択
        if self.movement_timer <= 0:
            if is_in_hotspot and self.random.random() < self.model.hotspot_pause_prob:
                self.movement_mode = "PAUSE"
                self.movement_timer = self.random.randint(1, 5)
            else:
                self.movement_mode = self.random.choice(["RW", "SL","PAUSE"])
                # RW: ランダムウォーク, SL: ステップランダムウォーク, PAUSE: 停止
                self.movement_timer = self.random.randint(1, 5)
                if self.movement_mode =="SL":
                    self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        
        # RWの実装
        if self.movement_mode == "RW":
            possible_steps = self.model.grid.get_neighborhood(
                self.pos,
                moore=True,
                include_center=False
            )
            empty_steps = [p for p in possible_steps if self.model.grid.is_cell_empty(p)]

            if len(empty_steps) > 0:
                new_position = self.random.choice(empty_steps)
                self.model.grid.move_agent(self, new_position)

        # SLの実装
        elif self.movement_mode == "SL":
            next_pos = (self.pos[0] + self.direction[0], self.pos[1] + self.direction[1])
            if not self.model.grid.out_of_bounds(next_pos) and self.model.grid.is_cell_empty(next_pos):
                self.model.grid.move_agent(self, next_pos)
            # else:
            #     # 移動できない場合はランダムに方向を変える
            #     self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
            
        # PAUSEの実装
        elif self.movement_mode == "PAUSE":
            # 停止状態では何もしない
            pass
        # タイマーをデクリメント
        self.movement_timer -= 1

    def update_state(self):
        """
        エージェントの状態を更新するメソッド
        """
        if self.state == "R":
            if self.random.random() < self.model.renewal_rate:
                self.state = "S"
            return
        
        if self.state == "INT":
            self.state = "S"
            return
        
        # 回復状態に遷移する条件
        if self.state == "I":
            if self.is_initial_infected:
                return # 初期感染者は回復しない
            if self.random.random() < self.model.recover_rate:
                self.state = "R"
            return
        
        # E状態に遷移する条件
        if self.state == "E":
            is_still_valid = False
            if self.infecting_agent is not None:
                neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True)
                neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)
                if self.infecting_agent in neighbors and self.infecting_agent.state == "I":
                    is_still_valid = True
            if is_still_valid:
                self.latency_timer -= 1
                if self.latency_timer <=0:
                    self.state = "I"
                    self.infecting_agent = None
            else:
                self.state = "INT"
                self.infecting_agent = None
            return

        # 自分がS状態でない場合は何もしない
        if self.state != "S":
            return
        # 周囲のエージェントを取得
        neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)

        # 周囲にいるI状態のエージェントがいるか確認
        infected_neighbors = [agent for agent in neighbors if agent.state == "I"]
        if len(infected_neighbors) > 0:
            contagion_check = self.random.random() < self.model.infection_rate # P_Contagion
            bt_on_check = self.random.random() < self.model.P_BT
            discoverable_check = self.random.random() < self.model.P_D
            accept_check = self.random.random() < self.model.P_acc

            if contagion_check and bt_on_check and discoverable_check and accept_check:
                self.state = "E"
                self.latency_timer = self.model.latency_time
                self.infecting_agent = self.random.choice(infected_neighbors)
            

    def step(self):
        self.calculate_hotspot_score()
        self.move()
        self.update_state()

class BlueToothWormModel(Model):
    """
    BlueToothワームの拡散モデル
    """
    def __init__(self, num_agents=100, width=100, height=100, infection_rate=0.9,initial_infected=1, latency_time=5,recover_rate=0.05,renewal_rate=0.01, P_BT=1.0, P_D=1.0,P_acc=1.0, hotspot_threshold=0.75, hotspot_pause_prob=0.9):
        super().__init__()
        self.num_agents = num_agents
        self.infection_rate = infection_rate
        self.latency_time = latency_time
        self.recover_rate = recover_rate
        self.renewal_rate = renewal_rate
        self.P_BT = P_BT
        self.P_D = P_D
        self.P_acc = P_acc
        self.grid = SingleGrid(width, height, torus=True)
        self.schedule = RandomActivation(self)
        self.initial_infected_positions = []
        self.hotspot_threshold = hotspot_threshold
        self.hotspot_pause_prob = hotspot_pause_prob

        self.datacollector = DataCollector(
            model_reporters={
                "S": compute_S,
                "E": compute_E,
                "I": compute_I,
                "R": compute_R,
                "INT": compute_INT
            }
        )

        for i in range(self.num_agents):
            a = SmartPhoneAgent(i, self)
            self.schedule.add(a)
            pos = self.random.choice(list(self.grid.empties))
            self.grid.place_agent(a, pos)
        
        # 初期感染者の設定
        infected_agents = self.random.sample(self.schedule.agents, initial_infected)
        for agent in infected_agents:
            agent.state = "I"
            agent.is_initial_infected = True
            self.initial_infected_positions.append(agent.pos)
    

    def step(self):
        """
        モデルのステップを実行するメソッド
        """
        self.datacollector.collect(self)
        self.schedule.step()

def run_experiment(params):
    """
    実験を実行する関数
    """
    model_init_params = params.copy()
    steps = model_init_params.pop('simulation_steps') 

    model = BlueToothWormModel(**model_init_params)
    for _ in range(steps):
        model.step()
    return model.datacollector.get_model_vars_dataframe()

if __name__ == "__main__":
    output_base_dir = "result_csv"
    os.makedirs(output_base_dir, exist_ok=True) 

    agent_counts = range(1000, 9001, 1000) 
    num_experiments = 300
    simulation_steps = 1000

    for agent_num in agent_counts:
        print(f"\n--- エージェント数: {agent_num} の並列実験を開始します ---")
        start_time = time.time()

        model_params = {
            "num_agents": agent_num,
            "width": 100,
            "height": 100,
            "infection_rate": 0.9,
            "initial_infected": 1,
            "latency_time": 5,
            "recover_rate": 0.03,
            "renewal_rate": 0.01,
            "P_BT": 1.0,
            "P_D": 1.0,
            "P_acc": 1.0,
            "hotspot_threshold": 0.5,
            "hotspot_pause_prob": 0.9,
            "simulation_steps": simulation_steps
        }

        params_list = [model_params for _ in range(num_experiments)]
        print(f"合計{num_experiments}回の実験 (Agents: {agent_num}) を開始します。")
        
        with multiprocessing.Pool(processes=None) as pool:
            all_results = list(tqdm(pool.imap(run_experiment, params_list), total=num_experiments, desc=f"実験進行度 (Agents: {agent_num})"))

        print("実験が完了しました。平均を計算します…")

        average_results = pd.concat(all_results).groupby(level=0).mean()

        output_filename = os.path.join(output_base_dir, f'average_results_agent_{agent_num}.csv')
        average_results.to_csv(output_filename)
        
        print(f"平均結果をCSVとして {output_filename} に保存しました。")
        
        end_time = time.time()
        print(f"実行時間 (Agents: {agent_num}): {end_time - start_time:.2f}秒")

    print("\nすべてのエージェント数でのシミュレーションが完了しました。")
