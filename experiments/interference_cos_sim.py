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

# --- データ収集用の関数 ---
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

# --- エージェントのクラス ---
class SmartPhoneAgent(Agent):
    """
    スマートフォンエージェントのクラス
    """
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.state = "S"
        self.latency_timer = 0
        self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        self.movement_mode = None
        self.movement_timer = 0
        self.infecting_agent = None
        self.is_initial_infected = False

    def move(self):
        """
        最寄りのホットスポットに向かうように、コサイン類似度で重み付けされた移動を行う。
        """
        is_in_hotspot = False
        nearest_hotspot_pos = None

        # 1. 最寄りのホットスポットを探し、近くにいるかを判定
        if self.model.hotspots:
            my_pos = np.array(self.pos)
            # 各ホットスポットまでの距離を計算
            distances = [np.linalg.norm(my_pos - np.array(h_pos)) for h_pos in self.model.hotspots]
            min_distance = np.min(distances)
            
            # ホットスポットの半径内にいるか判定
            if min_distance < self.model.hotspot_radius:
                is_in_hotspot = True
            
            # 後で方向計算に使うため、最も近いホットスポットの座標を保持
            nearest_hotspot_pos = self.model.hotspots[np.argmin(distances)]

        # 2. 移動モードの決定
        if self.movement_timer <= 0:
            # ホットスポット半径内にいれば、一定確率で停止する
            if is_in_hotspot and self.random.random() < self.model.hotspot_pause_prob:
                self.movement_mode = "PAUSE"
                self.movement_timer = self.random.randint(1, 5)
            else:
                self.movement_mode = self.random.choice(["RW", "SL", "PAUSE"])
                self.movement_timer = self.random.randint(1, 5)
            
            # SLモードの場合、次の進行方向をホットスポットを考慮して決定
            if self.movement_mode == "SL":
                all_directions = [(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]
                # ホットスポットが設定されている場合
                if nearest_hotspot_pos is not None:
                    vector_to_hotspot = np.array(nearest_hotspot_pos) - np.array(self.pos)
                    norm_to_hotspot = np.linalg.norm(vector_to_hotspot)
                    
                    if norm_to_hotspot > 0: # ホットスポット上にいなければ計算
                        weights = []
                        for d in all_directions:
                            vec_d = np.array(d)
                            # 各方向ベクトルとホットスポットへのベクトルのコサイン類似度を計算
                            similarity = np.dot(vector_to_hotspot, vec_d) / (norm_to_hotspot * np.linalg.norm(vec_d))
                            # 類似度を非負の重みに変換
                            weights.append(similarity + 1.1)
                        # 重みに基づいて次の方向を確率的に選択
                        self.direction = self.random.choices(all_directions, weights=weights, k=1)[0]
                    else: # ホットスポット上にいる場合はランダム
                        self.direction = self.random.choice(all_directions)
                else: # ホットスポットがない場合はランダム
                    self.direction = self.random.choice(all_directions)

        # 3. 移動の実行
        if self.movement_mode == "RW":
            possible_steps = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
            empty_steps = [p for p in possible_steps if self.model.grid.is_cell_empty(p)]

            if empty_steps:
                # ホットスポットが設定されている場合
                if nearest_hotspot_pos is not None:
                    vector_to_hotspot = np.array(nearest_hotspot_pos) - np.array(self.pos)
                    norm_to_hotspot = np.linalg.norm(vector_to_hotspot)

                    if norm_to_hotspot > 0: # ホットスポット上にいなければ計算
                        weights = []
                        for step_pos in empty_steps:
                            vector_to_step = np.array(step_pos) - np.array(self.pos)
                            # 各移動候補へのベクトルとホットスポットへのベクトルのコサイン類似度を計算
                            similarity = np.dot(vector_to_hotspot, vector_to_step) / (norm_to_hotspot * np.linalg.norm(vector_to_step))
                            weights.append(similarity + 1.1)
                        
                        if sum(weights) > 0:
                             new_position = self.random.choices(empty_steps, weights=weights, k=1)[0]
                             self.model.grid.move_agent(self, new_position)
                        else: 
                            new_position = self.random.choice(empty_steps)
                            self.model.grid.move_agent(self, new_position)
                    else: # ホットスポット上にいる場合はランダム
                        new_position = self.random.choice(empty_steps)
                        self.model.grid.move_agent(self, new_position)
                else: # ホットスポットがない場合はランダム
                    new_position = self.random.choice(empty_steps)
                    self.model.grid.move_agent(self, new_position)

        elif self.movement_mode == "SL":
            next_pos = (self.pos[0] + self.direction[0], self.pos[1] + self.direction[1])
            if not self.model.grid.out_of_bounds(next_pos) and self.model.grid.is_cell_empty(next_pos):
                self.model.grid.move_agent(self, next_pos)
        
        elif self.movement_mode == "PAUSE":
            pass
        
        self.movement_timer -= 1

    def update_state(self):
        if self.state == "R":
            if self.random.random() < self.model.renewal_rate: 
                self.state = "S"
            return
        
        if self.state == "INT":
            self.state = "S"
            return
        
        if self.state == "I":
            if not self.is_initial_infected and self.random.random() < self.model.recover_rate:
                   self.state = "R"
            return
            
        if self.state == "E":
            is_still_valid = False
            if self.infecting_agent is not None:
                neighbors = self.model.grid.get_cell_list_contents(self.model.grid.get_neighborhood(self.pos, moore=True))
                if self.infecting_agent in neighbors and self.infecting_agent.state == "I": 
                    is_still_valid = True
            
            if is_still_valid:
                self.latency_timer -= 1
                if self.latency_timer <= 0:
                    self.state = "I"
                    self.infecting_agent = None
            else:
                self.state = "INT"
                self.infecting_agent = None
            return

        # 1. 感染源(I)が近くにいるか？
        contact_radius = 1 
        neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False, radius=contact_radius)
        neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)
        
        infected_neighbors = [agent for agent in neighbors if agent.state == "I"]
        
        if len(infected_neighbors) > 0:
            # 2. 干渉係数を計算
            interference_factor = self.calculate_interference_factor()
            
            # 3. 実効感染率を計算
            effective_infection_rate = self.model.infection_rate * interference_factor
            
            # 4. 判定
            contagion_check = self.random.random() < effective_infection_rate
            bt_on_check = self.random.random() < self.model.P_BT
            discoverable_check = self.random.random() < self.model.P_D
            accept_check = self.random.random() < self.model.P_acc

            if contagion_check and bt_on_check and discoverable_check and accept_check:
                self.state = "E"
                self.latency_timer = self.model.latency_time
                self.infecting_agent = self.random.choice(infected_neighbors)

    def calculate_interference_factor(self):
        """
        周囲のエージェント数に基づいて干渉係数（通信成功率）を計算する。
        画像のグラフのような「指数関数的な減衰」を再現。
        """
        # --- パラメータ設定 ---
        radius = 5                # 検知半径 (m)
        interference_threshold = 5 # 干渉が起き始める人数
        min_success_rate = 0.01    # どんなに混んでも最低1%は成功するとする
        
        # 減衰率 (0.0 ~ 1.0)
        decay_rate = 0.85 

        # 指定半径(5m)以内のエージェントを取得
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False, radius=radius)
        num_neighbors = len(neighbors)

        # --- 干渉係数の計算 (指数関数モデル) ---
        if num_neighbors <= interference_threshold:
            # しきい値以下なら干渉なし
            return 1.0
        
        else:
            # しきい値を超えた分だけ計算
            excess_agents = num_neighbors - interference_threshold
            
            # 計算式: 減衰率の「超過人数」乗
            factor = decay_rate ** excess_agents
            
            # 最低値を下回らないようにする
            return max(factor, min_success_rate)
    def step(self):
        self.move()
        self.update_state()

# --- モデルのクラス ---
class BlueToothWormModel(Model):
    """
    BlueToothワームの拡散モデル
    """

    def __init__(self, num_agents=100, width=100, height=100, infection_rate=0.9,initial_infected=1, latency_time=5,recover_rate=0.05,renewal_rate=0.01, P_BT=1.0, P_D=1.0,P_acc=1.0, hotspot_pause_prob=0.9, num_hotspots=5, hotspot_radius=5):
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
        self.hotspot_pause_prob = hotspot_pause_prob

        self.num_hotspots = num_hotspots
        self.hotspot_radius = hotspot_radius
        self.hotspots = [] # ホットスポットの座標リスト

        self.datacollector = DataCollector(
            model_reporters={
                "S": compute_S, "E": compute_E, "I": compute_I,
                "R": compute_R, "INT": compute_INT
            }
        )
        
        # エージェントの作成と配置
        for i in range(self.num_agents):
            a = SmartPhoneAgent(i, self)
            self.schedule.add(a)
            pos = self.random.choice(list(self.grid.empties))
            self.grid.place_agent(a, pos)

        if self.grid.exists_empty_cells():
            possible_locations = list(self.grid.empties)
            num_to_select = min(self.num_hotspots, len(possible_locations))
            self.hotspots = self.random.sample(possible_locations, num_to_select)
        
        # 初期感染者の設定
        infected_agents = self.random.sample(self.schedule.agents, initial_infected)
        for agent in infected_agents:
            agent.state = "I"
            agent.is_initial_infected = True
            self.initial_infected_positions.append(agent.pos)
    
    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()

# --- 実験実行部分 ---
def run_experiment(params):
    model_init_params = params.copy()
    steps = model_init_params.pop('simulation_steps') 
    model = BlueToothWormModel(**model_init_params)
    for _ in range(steps):
        model.step()
    return model.datacollector.get_model_vars_dataframe()

# --- メイン実行部分 ---
if __name__ == "__main__":
    output_base_dir = "result_csv"
    os.makedirs(output_base_dir, exist_ok=True) 

    summary_txt_path = os.path.join(output_base_dir, "simulation_summary.txt")
    with open(summary_txt_path, "w") as f:
        f.write("Bluetoothワーム拡散シミュレーション実験結果\n")
        f.write("===============================\n")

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
            "hotspot_pause_prob": 0.9,
            "num_hotspots": 5,
            "hotspot_radius": 5,
            "simulation_steps": simulation_steps
        }

        params_list = [model_params for _ in range(num_experiments)]
        print(f"合計{num_experiments}回の実験 (Agents: {agent_num}) を開始します。")
        
        with multiprocessing.Pool(processes=None) as pool:
            all_results = list(tqdm(pool.imap(run_experiment, params_list), total=num_experiments, desc=f"実験進行度 (Agents: {agent_num})"))

        print("実験が完了しました。平均を計算します…")

        #--- 統計処理とTXT出力 ---
        final_infection_counts = []
        outbreak_threshold_5,outbreak_threshold_10 = 5,10
        outbreak_count_5,outbreak_count_10 = 0,0

        for df in all_results:
            last_step_data = df.iloc[-1]
            total_infected = last_step_data["I"]
            final_infection_counts.append(total_infected)
            if total_infected >= outbreak_threshold_5:
                outbreak_count_5 += 1
            if total_infected >= outbreak_threshold_10:
                outbreak_count_10 += 1
        
        average_infected = np.mean(final_infection_counts)
        outbreak_percentage_5 = (outbreak_count_5 / num_experiments) * 100
        outbreak_percentage_10 = (outbreak_count_10 / num_experiments) * 100

        with open(summary_txt_path, "a", encoding='utf-8') as f:
            f.write(f"エージェント数: {agent_num}\n")
            f.write(f"平均最終感染者数: {average_infected:.2f}\n")
            f.write(f"アウトブレイク発生率 (最終感染者数 >= {outbreak_threshold_5}): {outbreak_percentage_5:.2f}%\n")
            f.write(f"アウトブレイク発生率 (最終感染者数 >= {outbreak_threshold_10}): {outbreak_percentage_10:.2f}%\n")
            f.write("-------------------------------\n")

        average_results = pd.concat(all_results).groupby(level=0).mean()
        
        output_filename = os.path.join(output_base_dir, f'average_results_cosine_calculate_{agent_num}.csv')
        average_results.to_csv(output_filename)
        print(f"平均結果をCSVとして {output_filename} に保存しました。")
        
        end_time = time.time()
        print(f"実行時間 (Agents: {agent_num}): {end_time - start_time:.2f}秒")

    print("\nすべてのエージェント数でのシミュレーションが完了しました。")
