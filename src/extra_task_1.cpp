#include <chrono>
#include <opencv2/opencv.hpp>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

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

  // 初始化
  tools::Exiter exiter;
  tools::Plotter plotter;
  io::Camera camera(config_path);
  io::Gimbal gimbal(config_path);
  auto_aim::YOLO yolo(config_path, true);
  auto_aim::Solver solver(config_path);

  cv::Mat img;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  // EKF 初始协方差矩阵对角元（传给 Target 构造函数）
  Eigen::VectorXd P0_dig(11);
  P0_dig << 0.1, 1, 0.1, 1, 0.1, 1, 0.1, 1, 0.01, 0.01, 0.01;

  std::unique_ptr<auto_aim::Target> target = nullptr;

  while (!exiter.exit()) {
    camera.read(img, t);
    auto armors = yolo.detect(img);

    if (!armors.empty()) {
      auto & armor = armors.front();
      solver.set_R_gimbal2world(gimbal.q(t));
      solver.solve(armor);

      if (target == nullptr) {
        // 第一帧或重初始化：创建 Target 对象
        target = std::make_unique<auto_aim::Target>(armor, t, P0_dig, 0.2, 4);
        continue;  // 跳过显示，等待 EKF 收敛
      } else {
        // EKF 预测 + 更新
        target->predict(t);
        target->update(armor);

        // 如果 EKF 发散则重初始化
        if (target->diverged()) {
          target = nullptr;
          continue;
        }
      }

      // 从 EKF 状态向量中取角速度（索引 7）
      double omega = target->ekf_x()[7];

      // Plotter 输出角速度
      nlohmann::json plot_data;
      plot_data["omega"] = omega;
      plotter.plot(plot_data);

      // 在图像上显示角速度
      std::string text = "omega: " + std::to_string(omega) + " rad/s";
      tools::draw_text(img, text, cv::Point(30, 30), cv::Scalar(0, 255, 255));
    }

    cv::imshow("extra_task_1", img);
    cv::waitKey(1);
  }

  return 0;
}