#include <chrono>
#include <opencv2/opencv.hpp>
#include "tools/trajectory.hpp"
#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"
#include "tools/exiter.hpp"

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | | yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>("@config-path");
  if (cli.has("help") || !cli.has("@config-path")) {
    cli.printMessage();
    return 0;
  }

  // 初始化工具类
  tools::Exiter exiter;
  tools::Plotter plotter;

  // 初始化io类
  io::Camera camera(config_path);
  io::Gimbal gimbal(config_path);

  // 初始化auto_aim类
  auto_aim::YOLO yolo(config_path, true);
  auto_aim::Solver solver(config_path);

  cv::Mat img;
  //每个位置限定子弹数
  int shoot_count = 0;
  //单发模式
  bool last_aligned = false;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  while (!exiter.exit()) {
    // Your code start
   //从工业相机取一帧图像，存入 img，时间戳存入 t
    camera.read(img, t);
  //YOLOv5 神经网络检测图像中的装甲板
    auto armors = yolo.detect(img);
    if (!armors.empty()) {
        auto & armor = armors.front();

        //用当前云台四元数更新旋转矩阵（坐标转换用）
        solver.set_R_gimbal2world(gimbal.q(t));

        //PnP 解算
        solver.solve(armor);

        //从解算结果提取目标信息
        float target_yaw = armor.ypd_in_world[0];      // 目标yaw角（弧度）
        float target_pitch = armor.ypd_in_world[1];     // 目标pitch角（弧度）
        float distance = armor.ypd_in_world[2];         // 到目标的距离（米）
        float height = armor.xyz_in_world[2];            // 目标高度（米）

        //弹道补偿：子弹飞行会下坠，算需要抬多少角度
        auto state = gimbal.state();
        tools::Trajectory traj(state.bullet_speed, distance, height);
        if (!traj.unsolvable) {                         // 如果弹道有解（在射程内）
            target_pitch += traj.pitch;                 // 在原始pitch上增加补偿角
        }

        //判断是否对准：角度误差小于0.03
        float yaw_error = std::abs(target_yaw - state.yaw);
        float pitch_error = std::abs(target_pitch - state.pitch);
        bool aligned = (yaw_error < 0.03 && pitch_error < 0.03);

        //单发逻辑
        bool fire = aligned && !last_aligned && shoot_count < 10;
        if (fire) shoot_count++;      // 发射计数+1
        last_aligned = aligned;       // 记录本次对准状态，供下一帧判断"刚对准"

        //发云台控制指令
        gimbal.send(true, fire, target_yaw, target_pitch);

        //用 Plotter 输出
        nlohmann::json plot_data;
        plot_data["yaw"] = target_yaw * 180.0 / CV_PI;
        plot_data["pitch"] = target_pitch * 180.0 / CV_PI;
        plot_data["shoot_count"] = shoot_count;
        plotter.plot(plot_data);

        //在图像上画装甲板边框
        cv::rectangle(img, armor.box, cv::Scalar(0, 255, 0), 2);

        //在图像上显示颜色、类别、已发射子弹数
        std::string text = auto_aim::COLORS[armor.color] + " " +
                           auto_aim::ARMOR_NAMES[armor.name] +
                           " shots:" + std::to_string(shoot_count);
        tools::draw_text(img, text, armor.box.tl(), cv::Scalar(0, 255, 255));
    }

    //创建窗口显示处理后的图像
    cv::imshow("task_3", img);
    cv::waitKey(1);

    // Your code end
  }


  return 0;
}