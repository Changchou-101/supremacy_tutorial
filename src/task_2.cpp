#include <chrono>
#include <opencv2/opencv.hpp>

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
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  while (!exiter.exit()) {
    // Your code start
    camera.read(img, t);
    auto armors = yolo.detect(img);
    //如果检测到装甲板，取第一个作为目标
    if (!armors.empty()) {
        auto & armor = armors.front();

        //PnP 解算
        solver.set_R_gimbal2world(gimbal.q(t));
        solver.solve(armor);

        //从解算结果中获取目标角度
        float target_yaw = armor.ypd_in_world[0];
        float target_pitch = armor.ypd_in_world[1];

        //发送控制命令给云台
        gimbal.send(true, false, target_yaw, target_pitch);

        //用 Plotter 输出控制命令
        nlohmann::json plot_data;
        plot_data["yaw"] = target_yaw * 180.0 / CV_PI;     // 转成角度
        plot_data["pitch"] = target_pitch * 180.0 / CV_PI;
        plotter.plot(plot_data);

        //在图像上画框和文字
        cv::rectangle(img, armor.box, cv::Scalar(0, 255, 0), 2);
        std::string text = auto_aim::COLORS[armor.color] + " " +
                           auto_aim::ARMOR_NAMES[armor.name];
        tools::draw_text(img, text, armor.box.tl(), cv::Scalar(0, 255, 255));
    }

    // 9. 显示图像
    cv::imshow("task_2", img);
    cv::waitKey(1);

    // Your code end
  }
  return 0;
}