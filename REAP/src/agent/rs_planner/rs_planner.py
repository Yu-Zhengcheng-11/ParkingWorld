import copy


class RsPlanner(object):
    def __init__(self, step_ratio: float, zuni: float) -> None:
        self.route = None
        self.actions = []
        self.replay_buffer_actions = []
        self.step_ratio = step_ratio
        self.zuni = zuni

    def reset(self, ):
        self.route = None # ← 这里清空 route
        self.actions.clear()
        self.replay_buffer_actions.clear()

    def set_rs_path(self, rs_path):
        action_type = {'L': 1, 'S': 0, 'R': -1}
        self.route = rs_path # ← 这里把 route 设为一条新的 RS 路径
        step_ratio = self.step_ratio
        action_list = []
        for i in range(len(rs_path.ctypes)):
            steer = action_type[rs_path.ctypes[i]]
            step_len = rs_path.lengths[i] / step_ratio  # 2.5 * 0.05
            action_list.append([steer, step_len])

        # divide the action
        filtered_actions = []
        for action in action_list:
            action[0] *= 0.85
            if abs(action[1]) < (1 * self.zuni) and abs(action[1]) > 1e-3:
                filtered_actions.append(action)
            elif action[1] > (1 * self.zuni):
                while action[1] > (1 * self.zuni):
                    filtered_actions.append([action[0], (1 * self.zuni)])
                    action[1] -= (1 * self.zuni)
                if abs(action[1]) > 1e-3:
                    filtered_actions.append(action)
            elif action[1] < -(1 * self.zuni):
                while action[1] < -(1 * self.zuni):
                    filtered_actions.append([action[0], -(1 * self.zuni)])
                    action[1] += (1 * self.zuni)
                if abs(action[1]) > 1e-3:
                    filtered_actions.append(action)

        # last_index = int(len(filtered_actions) * (1 - drop_rate))
        # last_index = max(min(last_index, len(filtered_actions)), 0)
        # filtered_actions = filtered_actions[:last_index]

        self.actions = filtered_actions
        self.replay_buffer_actions = self.process_list(filtered_actions)

    def process_list(self, input_list):
        tmp_list = copy.deepcopy(input_list)
        # 1. 按照第一个值分段
        segments = []
        current_segment = []
        prev_value = None

        for item in tmp_list:
            if item[0] != prev_value:
                if current_segment:
                    segments.append(current_segment)
                current_segment = [item]
            else:
                current_segment.append(item)
            prev_value = item[0]

        # 最后一段需要加入到segments
        if current_segment:
            segments.append(current_segment)

        # 2. 对每一段中的第二个值进行从后往前累加
        for segment in segments:
            accumulated_sum = 0  # 用于累加第二个值
            for i in range(len(segment) - 1, -1, -1):  # 从后往前遍历
                accumulated_sum += segment[i][1]
                # 如果累加值大于1，则设为1；小于-1，则设为-1
                if accumulated_sum > 1:
                    segment[i][1] = 1
                elif accumulated_sum < -1:
                    segment[i][1] = -1
                else:
                    segment[i][1] = accumulated_sum

        # 3. 将处理后的分段列表合并成一个新的列表并返回
        result = [item for segment in segments for item in segment]
        return result

    def get_rs_action(self, action_nums=1):
        # 从动作序列中取出前 action_nums 个动作
        action = self.actions[:action_nums]
        # 如果动作不够，用零动作填充
        action = action + [[0, 0]] * (action_nums - len(action))
        # 从 self.actions 中删除已取出的动作
        self.actions = self.actions[action_nums:]

        return action

    def get_replay_buffer_actions(self, action_nums=1):
        replay_buffer_actions = self.replay_buffer_actions[:action_nums]
        replay_buffer_actions = replay_buffer_actions + [[0, 0]] * (action_nums - len(replay_buffer_actions))
        self.replay_buffer_actions = self.replay_buffer_actions[action_nums:]

        if len(self.replay_buffer_actions) == 0 and self.route is not None:
            self.reset()
        return replay_buffer_actions

