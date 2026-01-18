#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "Eigen/Core"
#include "Eigen/Dense"

using namespace std;

constexpr int INPUT_NODES = 784;        // 入力層のノード数
constexpr int HIDDEN_NODES = 128;       // 隠れ層のノード数
constexpr int OUTPUT_NODES = 10;        // 出力層のノード数
constexpr double LEARNING_RATE = 0.01;  // 学習率
constexpr int EPOCHS = 10;              // エポック数

double sigmoid(double _x) { return 1.0 / (1.0 + exp(-_x)); }  // sigmoid関数
double sigmoid_d(double _x) { return _x * (1.0 - _x); }       // sigmoidの微分

double relu(double _x) { return max(0.0, _x); }            // relu関数
double relu_d(double _y) { return _y > 0.0 ? 1.0 : 0.0; }  // reluの微分

class NeuralNetwork {
 private:
  Eigen::MatrixXd w_ih;            // 入力層 -> 隠れ層の重み
  Eigen::MatrixXd w_ho;            // 隠れ層 -> 出力層の重み
  Eigen::VectorXd hidden_outputs;  // 隠れ層の出力

 public:
  // 初期化
  NeuralNetwork() {
    // 隠れ層
    double weight_scale_ih = sqrt(2.0 / INPUT_NODES);                             // He初期化係数
    w_ih = Eigen::MatrixXd::Random(HIDDEN_NODES, INPUT_NODES) * weight_scale_ih;  // He初期化

    // 出力層
    double weight_scale_ho = sqrt(1.0 / HIDDEN_NODES);  // Xavier初期化係数
    w_ho = Eigen::MatrixXd::Random(OUTPUT_NODES, HIDDEN_NODES) * weight_scale_ho;  // Xavier初期化
  }

  // 順伝播を行う
  Eigen::VectorXd query(const Eigen::VectorXd& _inputs) {
    // 隠れ層
    Eigen::VectorXd hidden_inputs = w_ih * _inputs;   // 重み行列と入力行列を掛けた結果を出力とする
    hidden_outputs = hidden_inputs.unaryExpr(&relu);  // 出力にReluを適応する

    // 出力層
    Eigen::VectorXd final_inputs =
        w_ho * hidden_outputs;  // 重み行列と隠れ層の出力行列を掛けた結果を出力とする
    Eigen::VectorXd final_outputs = final_inputs.unaryExpr(&sigmoid);  // 出力にSigmoidを適応する
    return final_outputs;
  }

  // 学習
  void train(const Eigen::VectorXd& _inputs, const Eigen::VectorXd& _targets) {
    Eigen::VectorXd final_outputs = query(_inputs);  // 順伝搬

    Eigen::VectorXd output_errors = _targets - final_outputs;          // 誤差計算
    Eigen::VectorXd hidden_errors = w_ho.transpose() * output_errors;  // 隠れ層の誤差計算

    // 出力層の勾配
    Eigen::VectorXd output_gradients =
        output_errors.cwiseProduct(final_outputs.unaryExpr(&sigmoid_d));
    w_ho += LEARNING_RATE * (output_gradients * hidden_outputs.transpose());  // 出力層の重み更新

    // 隠れ層の勾配
    Eigen::VectorXd hidden_gradients =
        hidden_errors.cwiseProduct(hidden_outputs.unaryExpr(&relu_d));
    w_ih += LEARNING_RATE * (hidden_gradients * _inputs.transpose());  // 隠れ層の重み更新
  }
};

int read_int(ifstream& file) {
  unsigned char bytes[4];
  file.read((char*)bytes, 4);
  return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

void load_mnist(const string& _image_path, const string& _label_path,
                vector<Eigen::VectorXd>& _images, vector<int>& _labels) {
  ifstream img_file(_image_path, ios::binary);
  ifstream lbl_file(_label_path, ios::binary);

  if (not(img_file.is_open() and lbl_file.is_open())) exit(1);

  read_int(img_file);

  int num_items = read_int(img_file);
  int rows = read_int(img_file);
  int cols = read_int(img_file);

  cout << "num_items: " << num_items << endl;
  cout << "rows: " << rows << endl;
  cout << "cols: " << cols << endl;

  read_int(lbl_file);
  read_int(lbl_file);

  _images.reserve(num_items);
  _labels.resize(num_items);

  for (int i = 0; i < num_items; ++i) {
    unsigned char label;
    lbl_file.read((char*)&label, 1);
    _labels[i] = (int)label;
    Eigen::VectorXd img_vec(rows * cols);
    for (int j = 0; j < rows * cols; ++j) {
      unsigned char pixel;
      img_file.read((char*)&pixel, 1);
      img_vec[j] = pixel / 255.0;
    }
    _images.emplace_back(img_vec);
  }
}

int main() {
  vector<Eigen::VectorXd> train_images, test_images;
  vector<int> train_labels, test_labels;

  load_mnist("train-images.idx3-ubyte", "train-labels.idx1-ubyte", train_images, train_labels);
  load_mnist("t10k-images.idx3-ubyte", "t10k-labels.idx1-ubyte", test_images, test_labels);

  NeuralNetwork nn;

  for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
    for (size_t i = 0; i < train_images.size(); ++i) {
      Eigen::VectorXd targets = Eigen::VectorXd::Constant(OUTPUT_NODES, 0.01);
      targets[train_labels[i]] = 0.99;
      nn.train(train_images[i], targets);
    }
    cout << "Epoch " << epoch << " done" << endl;

    int correct_count = 0;
    for (size_t i = 0; i < test_images.size(); ++i) {
      Eigen::VectorXd outputs = nn.query(test_images[i]);
      int predicted_label;
      outputs.maxCoeff(&predicted_label);
      if (predicted_label == test_labels[i])
        correct_count++;
    }

    double accuracy = (double)correct_count / test_images.size() * 100.0;
    cout << "Accuracy: " << accuracy << "%" << endl;
  }

  return 0;
}
