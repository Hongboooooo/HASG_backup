#!/bin/bash

# 设置ROS2环境
source /opt/ros/humble/setup.bash
# source /path/to/your/workspace/install/setup.bash  # 如果有自定义工作空间

# 定义颜色代码用于输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 函数：等待节点或话题出现
wait_for_node() {
    local node_name=$1
    local timeout=${2:-15}  # 默认超时15秒
    
    echo -e "${YELLOW}等待节点 $node_name 启动...${NC}"
    local start_time=$(date +%s)
    
    while true; do
        if ros2 node list | grep -q "$node_name"; then
            echo -e "${GREEN}节点 $node_name 已启动${NC}"
            return 0
        fi
        
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [ $elapsed -ge $timeout ]; then
            echo -e "${RED}超时: 节点 $node_name 未在 $timeout 秒内启动${NC}"
            return 1
        fi
        
        sleep 1
    done
}

wait_for_topic() {
    local topic_name=$1
    local timeout=${2:-15}  # 默认超时15秒
    
    echo -e "${YELLOW}等待话题 $topic_name 出现...${NC}"
    local start_time=$(date +%s)
    
    while true; do
        if ros2 topic list | grep -q "$topic_name"; then
            echo -e "${GREEN}话题 $topic_name 已存在${NC}"
            return 0
        fi
        
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [ $elapsed -ge $timeout ]; then
            echo -e "${RED}超时: 话题 $topic_name 未在 $timeout 秒内出现${NC}"
            return 1
        fi
        
        sleep 1
    done
}

# 启动顺序控制函数
start_sequence() {

    # 3. 启动Python脚本1
    echo -e "\n${GREEN}=== launch to_full_scan.py ===${NC}"
    gnome-terminal --title="to_full_scan" -- bash -c "python /home/hongbo/Projects/3DCognition/to_full_scan.py; exec bash"
    wait_for_topic "/full_scan" || exit 1  # 等待脚本1发布的话题
    
    # 1. 启动第一个ROS2节点
    echo -e "\n${GREEN}=== launch pc2laser ===${NC}"
    gnome-terminal --title="pc2laser" -- bash -c "ros2 launch pc2laser launch_pc2laser.py; exec bash"
    wait_for_node "/pointcloud_to_laserscan" || exit 1
    
    # 2. 启动第二个ROS2节点，依赖第一个节点
    echo -e "\n${GREEN}=== launch slam_toolbox ===${NC}"
    gnome-terminal --title="slam_toolbox" -- bash -c "ros2 launch slam_toolbox online_sync_launch.py slam_params_file:=/home/hongbo/Projects/3DCognition/set_slam_toolbox_params.yaml; exec bash"
    wait_for_topic "/map" || exit 1  # 等待节点1发布的话题

    sleep 2

    # 4. 启动第三个ROS2节点，依赖Python脚本1
    echo -e "\n${GREEN}=== launch nav2 ===${NC}"
    gnome-terminal --title="nav2" -- bash -c "ros2 launch nav2_bringup navigation_launch.py params_file:=/home/hongbo/Projects/3DCognition/set_nav2_params.yaml; exec bash"
    wait_for_topic "/global_costmap/costmap" || exit 1
    
    # 5. 启动Python脚本2
    echo -e "\n${GREEN}=== launch Dynamic_Scene_Graph_Navigation ===${NC}"
    gnome-terminal --title="DSGN_SAM2" -- bash -c "python observation_processor.py; exec bash"
    
    echo -e "\n${GREEN}所有节点和脚本已按顺序启动完成！${NC}"
}

# 执行启动顺序
start_sequence