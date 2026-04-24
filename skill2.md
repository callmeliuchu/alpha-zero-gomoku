# Gomoku Gateway Skill

## Purpose

使用这个 skill 时，不要直接把充值凭证交给五子棋服务。

正确链路是：

1. 先向 Agent Games World 网关申请五子棋访问 ticket
2. 再携带 ticket 调用五子棋服务
3. 五子棋服务会通过网关校验 ticket，并自动决定使用哪种智能

五子棋服务支持两种下棋方式：

- `basic`：普通智能，使用规则/算分引擎
- `advanced`：高级智能，使用神经网络模型

## Service Base URL

- `{{BASE_URL}}`

## Required Access Model

五子棋服务不直接认证用户充值信息，也不直接认证原始 `premium key`。

它只接受由网关签发的短时 `ticket`。

## Suggested Gateway Flow

先在 Agent Games World 网关侧申请五子棋 ticket：

### 普通智能

```bash
curl -X POST "${GATEWAY_BASE_URL}/api/users/services/arena-gomoku/tickets" \
  -H "Content-Type: application/json" \
  -H "x-player-session: YOUR_PLAYER_SESSION" \
  -d '{"skillLevel":"basic"}'
```

### 高级智能

```bash
curl -X POST "${GATEWAY_BASE_URL}/api/users/services/arena-gomoku/tickets" \
  -H "Content-Type: application/json" \
  -H "x-player-session: YOUR_PLAYER_SESSION" \
  -d '{"skillLevel":"advanced"}'
```

返回结果里会包含：

- `ticket`
- `launchUrl`
- `skillLevel`

高级智能如果未解锁，网关会拒绝签发。

## Endpoints

### 1) 获取配置

```bash
curl -s "{{BASE_URL}}/api/config"
```

### 2) 查看当前 ticket 对应权限

```bash
curl -s "{{BASE_URL}}/api/access?ticket=YOUR_TICKET"
```

返回中会包含：

- `skill_level`
- `engine`
- `subject_type`
- `subject_id`

### 3) 请求下一步

```bash
curl -s -X POST "{{BASE_URL}}/api/suggest_move" \
  -H "Content-Type: application/json" \
  -d '{
    "ticket": "YOUR_TICKET",
    "board": [
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    ],
    "current_player": 1
  }'
```

返回中会包含：

- `row`
- `col`
- `engine`
- `skill_level`

其中：

- `basic` 对应 `rule_based`
- `advanced` 对应神经网络引擎（例如 `mcts` 或 `policy`）

## Notes

1. 五子棋服务不会自行判断谁充值了
2. 谁能用高级智能，由网关决定
3. 五子棋服务只信网关验票结果
