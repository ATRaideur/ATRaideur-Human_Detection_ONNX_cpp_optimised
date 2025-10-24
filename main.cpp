#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <array>
#include <chrono>
#include <cstring>
#include "ThreadedVideoStream.h"


// configs
struct PreprocessConfig {
    static constexpr int INPUT_WIDTH  = 800;
    static constexpr int INPUT_HEIGHT = 800;
    static constexpr int PAD_VALUE    = 114;
    static constexpr std::array<float,3> IMG_MEAN = {123.675f, 116.28f, 103.53f};
    static constexpr std::array<float,3> IMG_STD  = {58.395f, 57.12f, 57.375f};
};

// COCO class names
const std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
};

// ------------------- Letterbox -------------------
struct LetterboxResult {
    cv::Mat padded;
    float scale;
    int left;
    int top;
};

LetterboxResult letterbox_improved(const cv::Mat& img,
                                   cv::Size target_size = cv::Size(PreprocessConfig::INPUT_WIDTH,
                                                                   PreprocessConfig::INPUT_HEIGHT),
                                   int pad_value = PreprocessConfig::PAD_VALUE,
                                   bool auto_pad = false,  // RTMDet typically uses False
                                   bool scale_fill = false, // RTMDet uses False
                                   bool scale_up = true)    // Allow scaling up smaller images
{
    int h0 = img.rows;
    int w0 = img.cols;
    int target_w = target_size.width;
    int target_h = target_size.height;

    // Calculate scale - this is critical for accuracy
    float scale = std::min(static_cast<float>(target_w)/w0,
                          static_cast<float>(target_h)/h0);

    // RTMDet typically allows upscaling, but you can disable it for small images
    if (!scale_up && scale > 1.0f) {
        scale = 1.0f;
    }

    int new_w = static_cast<int>(std::round(w0 * scale));
    int new_h = static_cast<int>(std::round(h0 * scale));

    // Use INTER_LINEAR for upscale
    int interpolation = (scale > 1.0f) ? cv::INTER_LINEAR : cv::INTER_AREA;

    cv::Mat img_resized;
    cv::resize(img, img_resized, cv::Size(new_w, new_h), 0, 0, interpolation);

    int pad_w = target_w - new_w;
    int pad_h = target_h - new_h;

    // Center padding for better accuracy
    int top  = pad_h / 2;
    int bottom = pad_h - top;
    int left = pad_w / 2;
    int right = pad_w - left;

    // Create padded image
    cv::Mat padded;
    cv::copyMakeBorder(img_resized, padded, top, bottom, left, right,
                      cv::BORDER_CONSTANT, cv::Scalar(pad_value, pad_value, pad_value));

    return {padded, scale, left, top};
}

// ONNX preprocess
struct PreprocessResult {
    std::vector<float> img_nchw; // Flattened NCHW for ONNX Runtime
    float scale;
    int pad_left;
    int pad_top;
};

PreprocessResult preprocess_for_onnx_optimized(const cv::Mat& img_bgr) {
    // Apply letterbox
    LetterboxResult lres = letterbox_improved(img_bgr);

    // Convert BGR to RGB and to float32 in one step for efficiency
    cv::Mat img_rgb_float;
    lres.padded.convertTo(img_rgb_float, CV_32FC3);
    cv::cvtColor(img_rgb_float, img_rgb_float, cv::COLOR_BGR2RGB);

    // Use cv::Scalar for per-channel mean/std (avoids the arithm_op assertion)
    cv::Scalar mean_scalar(PreprocessConfig::IMG_MEAN[0],
                           PreprocessConfig::IMG_MEAN[1],
                           PreprocessConfig::IMG_MEAN[2]);
    cv::Scalar std_scalar(PreprocessConfig::IMG_STD[0],
                          PreprocessConfig::IMG_STD[1],
                          PreprocessConfig::IMG_STD[2]);

    cv::Mat normalized;
    cv::subtract(img_rgb_float, mean_scalar, normalized);
    cv::divide(normalized, std_scalar, normalized);

    // Convert HWC to CHW format efficiently and safely
    int h = normalized.rows;
    int w = normalized.cols;
    std::vector<float> img_nchw(3 * h * w);

    // Split channels
    std::vector<cv::Mat> channels(3);
    cv::split(normalized, channels);

    for (int c = 0; c < 3; ++c) {
        // Ensure channel is continuous; if not, copy row-by-row
        if (channels[c].isContinuous()) {
            const float* src = channels[c].ptr<float>(0);
            float* dst = img_nchw.data() + c * h * w;
            std::memcpy(dst, src, h * w * sizeof(float));
        } else {
            float* dst = img_nchw.data() + c * h * w;
            for (int i = 0; i < h; ++i) {
                const float* rowptr = channels[c].ptr<float>(i);
                std::memcpy(dst + i * w, rowptr, w * sizeof(float));
            }
        }
    }

    return {img_nchw, lres.scale, lres.left, lres.top};
}

// ------------------- Main -------------------
int main() {
    try {
        bool debug_mode = false;
        bool filter_person_only = true;
        const float score_threshold = 0.5f;

        // ONNX Runtime init
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rtmdet");
        Ort::SessionOptions session_options;

        // Optional: Enable GPU if available (comment out if you want CPU only)
        // OrtCUDAProviderOptions cuda_options;
        // session_options.AppendExecutionProvider_CUDA(cuda_options);

        Ort::Session session(env, "rtmdet_s.onnx", session_options);

        // Get input name
        Ort::AllocatorWithDefaultOptions allocator;
        size_t num_input_nodes = session.GetInputCount();
        std::vector<Ort::AllocatedStringPtr> input_names_ptr;
        std::vector<const char*> input_node_names;
        input_names_ptr.reserve(num_input_nodes);
        input_node_names.reserve(num_input_nodes);

        for(size_t i = 0; i < num_input_nodes; i++) {
            auto input_name = session.GetInputNameAllocated(i, allocator);
            input_node_names.push_back(input_name.get());
            input_names_ptr.push_back(std::move(input_name));
        }

        // Get output names
        size_t num_output_nodes = session.GetOutputCount();
        std::vector<Ort::AllocatedStringPtr> output_names_ptr;
        std::vector<const char*> output_node_names;
        output_names_ptr.reserve(num_output_nodes);
        output_node_names.reserve(num_output_nodes);

        for(size_t i = 0; i < num_output_nodes; i++) {
            auto output_name = session.GetOutputNameAllocated(i, allocator);
            output_node_names.push_back(output_name.get());
            output_names_ptr.push_back(std::move(output_name));
        }

        std::cout << "ONNX input name: " << input_node_names[0] << std::endl;
        std::cout << "Number of outputs: " << num_output_nodes << std::endl;

        cv::VideoCapture cap("3.mp4");

        auto prev_time = std::chrono::high_resolution_clock::now();

        while(true){
            cv::Mat frame;
            if(!cap.read(frame)) {
                std::cout << "Impossible de lire une frame" << std::endl;
                break;
            }

            cv::Mat display = frame.clone();
            int h_orig = frame.rows;
            int w_orig = frame.cols;

            PreprocessResult prep = preprocess_for_onnx_optimized(frame);

            std::array<int64_t,4> input_shape = {1, 3, PreprocessConfig::INPUT_HEIGHT, PreprocessConfig::INPUT_WIDTH};
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                mem_info, prep.img_nchw.data(), prep.img_nchw.size(), input_shape.data(), input_shape.size()
            );

            // Run inference
            std::vector<Ort::Value> outputs = session.Run(
                Ort::RunOptions{nullptr},
                input_node_names.data(),
                &input_tensor,
                1,
                output_node_names.data(),
                num_output_nodes
            );

            // ---------- Postprocess (robust) ----------
            if (outputs.size() == 0) {
                if (debug_mode) std::cerr << "No outputs from model." << std::endl;
                continue;
            }

            // Info for first output (bboxes)
            auto bbox_info = outputs[0].GetTensorTypeAndShapeInfo();
            auto bbox_shape = bbox_info.GetShape();
            int64_t num_detections = 0;
            int bbox_dim = 5; // default guess (x1,y1,x2,y2,score)

            if(bbox_shape.size() == 3) {  // [1, N, D]
                num_detections = bbox_shape[1];
                bbox_dim = static_cast<int>(bbox_shape[2]);
            } else if(bbox_shape.size() == 2) {  // [N, D]
                num_detections = bbox_shape[0];
                bbox_dim = static_cast<int>(bbox_shape[1]);
            } else {
                std::cerr << "Unexpected bbox shape dimension: " << bbox_shape.size() << std::endl;
                // still try to continue
                int64_t prod = 1;
                for (auto d : bbox_shape) prod *= d;
                if (prod % 5 == 0) {
                    num_detections = prod / 5;
                    bbox_dim = 5;
                } else {
                    continue;
                }
            }

            // Debug: print shapes & types
            if (debug_mode) {
                std::cout << "[DEBUG] bbox output shape: ";
                for (auto &d: bbox_shape) std::cout << d << " ";
                std::cout << " | element type: " << bbox_info.GetElementType() << std::endl;
                // print a few bbox raw values
                float* bbox_data_probe = outputs[0].GetTensorMutableData<float>();
                int64_t numVals = 1;
                for (auto d : bbox_shape) numVals *= d;
                int toPrint = static_cast<int>(std::min<int64_t>(numVals, 24));
                std::cout << "[DEBUG] first bbox raw values: ";
                for (int i = 0; i < toPrint; ++i) std::cout << bbox_data_probe[i] << " ";
                std::cout << std::endl;
            }

            float* bbox_data = outputs[0].GetTensorMutableData<float>();

            // Heuristic: are coords normalized (0..1)? Check few x1 values
            bool normalized_coords = false;
            for (int64_t i = 0; i < std::min<int64_t>(num_detections, 5); ++i) {
                float maybe_x1 = bbox_data[i * bbox_dim + 0];
                if (maybe_x1 >= 0.0f && maybe_x1 <= 1.0f) {
                    normalized_coords = true;
                } else {
                    normalized_coords = false;
                    break;
                }
            }
            if (debug_mode) std::cout << "[DEBUG] normalized_coords? " << normalized_coords << std::endl;

            // Prepare label data handling
            // Could be:
            // - second output is int64 labels per box
            // - second output is float scores with shape [N, C] or [1, N, C]
            // - or class index is appended to bbox dims (e.g., dim >=6)
            int64_t* labels_i64 = nullptr;
            float* labels_scores = nullptr;
            std::vector<int64_t> labels_shape;
            bool labels_are_scores = false;
            if (num_output_nodes > 1) {
                auto info1 = outputs[1].GetTensorTypeAndShapeInfo();
                labels_shape = info1.GetShape();
                if (debug_mode) {
                    std::cout << "[DEBUG] second output shape: ";
                    for (auto &d: labels_shape) std::cout << d << " ";
                    std::cout << " | element type: " << info1.GetElementType() << std::endl;
                }
                if (info1.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                    labels_i64 = outputs[1].GetTensorMutableData<int64_t>();
                    if (debug_mode) std::cout << "[DEBUG] labels read as int64." << std::endl;
                } else if (info1.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    labels_scores = outputs[1].GetTensorMutableData<float>();
                    labels_are_scores = true;
                    if (debug_mode) std::cout << "[DEBUG] labels read as float scores (need argmax)." << std::endl;
                } else if (info1.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
                    // Some models might use int32
                    int* labels_i32 = outputs[1].GetTensorMutableData<int>();
                    // Convert to int64 buffer (simple approach: copy into vector)
                    static std::vector<int64_t> tmp_labels_i64;
                    tmp_labels_i64.resize(labels_shape.size() ? labels_shape[0] : 0);
                    for (size_t ii = 0; ii < tmp_labels_i64.size(); ++ii) tmp_labels_i64[ii] = labels_i32[ii];
                    labels_i64 = tmp_labels_i64.data();
                    if (debug_mode) std::cout << "[DEBUG] labels read as int32 and converted." << std::endl;
                } else {
                    if (debug_mode) std::cout << "[DEBUG] second output element type not recognized for labels." << std::endl;
                }
            }

            // Postprocess loop
            for(int64_t i = 0; i < num_detections; i++) {
                // defensive bounds check
                int64_t base_idx = i * bbox_dim;
                if (base_idx + 3 >= num_detections * bbox_dim) break;

                float x1 = bbox_data[base_idx + 0];
                float y1 = bbox_data[base_idx + 1];
                float x2 = bbox_data[base_idx + 2];
                float y2 = bbox_data[base_idx + 3];
                float score = (bbox_dim > 4) ? bbox_data[base_idx + 4] : 1.0f;

                // Some models put the class index after score inside bbox vector
                int label = -1;
                if (bbox_dim >= 6) {
                    // try to read a class index from bbox vector (if it looks integer-like)
                    float possible_label = bbox_data[base_idx + 5];
                    int possible_label_int = static_cast<int>(std::round(possible_label));
                    // sanity check: within COCO range
                    if (possible_label_int >= 0 && possible_label_int < static_cast<int>(COCO_CLASSES.size())) {
                        label = possible_label_int;
                        if (debug_mode) std::cout << "[DEBUG] label taken from bbox vector: " << label << std::endl;
                    }
                }

                // If second output is int64 labels per box, use it
                if (labels_i64 && (label == -1)) {
                    // labels_i64 might be [N] or [1,N] or [N,1]
                    label = static_cast<int>(labels_i64[i]);
                }

                // If labels are scores (float), perform argmax
                if (labels_are_scores && (label == -1)) {
                    // handle shapes [N, C] or [1, N, C]
                    if (labels_shape.size() == 2) {
                        // [N, C]
                        int64_t N = labels_shape[0];
                        int64_t C = labels_shape[1];
                        if (i < N) {
                            float* row = labels_scores + i * C;
                            int bestc = 0;
                            float bestv = row[0];
                            for (int c = 1; c < C; ++c) {
                                if (row[c] > bestv) { bestv = row[c]; bestc = c; }
                            }
                            label = bestc;
                        }
                    } else if (labels_shape.size() == 3) {
                        // [1, N, C] or [B, N, C] - assume 1 batch
                        int64_t B = labels_shape[0];
                        int64_t N = labels_shape[1];
                        int64_t C = labels_shape[2];
                        if (N > 0 && i < N) {
                            float* row = labels_scores + (i * C); // assuming batch 0
                            // if shapes are [1,N,C], labels_scores layout is contiguous as [1*N*C]
                            int bestc = 0;
                            float bestv = row[0];
                            for (int c = 1; c < C; ++c) {
                                if (row[c] > bestv) { bestv = row[c]; bestc = c; }
                            }
                            label = bestc;
                        }
                    } else if (labels_shape.size() == 1) {
                        // [N] floats representing class ids? unlikely, but try
                        label = static_cast<int>(std::round(labels_scores[i]));
                    }
                }

                // If bbox coords are normalized (0..1), convert to padded input size first
                if (normalized_coords) {
                    x1 *= PreprocessConfig::INPUT_WIDTH;
                    x2 *= PreprocessConfig::INPUT_WIDTH;
                    y1 *= PreprocessConfig::INPUT_HEIGHT;
                    y2 *= PreprocessConfig::INPUT_HEIGHT;
                }

                // Undo letterbox transformation (padded -> original)
                x1 = (x1 - prep.pad_left) / prep.scale;
                y1 = (y1 - prep.pad_top) / prep.scale;
                x2 = (x2 - prep.pad_left) / prep.scale;
                y2 = (y2 - prep.pad_top) / prep.scale;

                // Clip to image bounds
                x1 = std::max(0.0f, std::min(x1, static_cast<float>(w_orig)));
                y1 = std::max(0.0f, std::min(y1, static_cast<float>(h_orig)));
                x2 = std::max(0.0f, std::min(x2, static_cast<float>(w_orig)));
                y2 = std::max(0.0f, std::min(y2, static_cast<float>(h_orig)));

                if (score < score_threshold) continue;

                // If label still unknown and bbox_dim==5 (no label info), keep label = -1
                // Debug print for each detection (first few)
                if (debug_mode && i < 10) {
                    std::cout << "[DEBUG] det " << i << " x1=" << x1 << " y1=" << y1 << " x2=" << x2 << " y2=" << y2
                              << " score=" << score << " label=" << label << std::endl;
                }

                // If you want to draw only persons (COCO index 0), enforce that.
                if (filter_person_only) {
                    if (label != 0) continue;
                }

                cv::Scalar navy_blue = cv::Scalar(128, 0, 0);
                cv::Scalar white = cv::Scalar(255, 255, 255);
                cv::Scalar light_navy = cv::Scalar(180, 60, 60);

                // Calculate bounding box dimensions
                int bbox_width = static_cast<int>(x2 - x1);
                int bbox_height = static_cast<int>(y2 - y1);
                cv::Point top_left = cv::Point(static_cast<int>(x1), static_cast<int>(y1));
                cv::Point bottom_right = cv::Point(static_cast<int>(x2), static_cast<int>(y2));

                // Ensure bounding box is within image bounds
                top_left.x = std::max(0, top_left.x);
                top_left.y = std::max(0, top_left.y);
                bottom_right.x = std::min(display.cols - 1, bottom_right.x);
                bottom_right.y = std::min(display.rows - 1, bottom_right.y);

                // 1. Draw semi-transparent overlay inside bounding box
                if (bbox_width > 0 && bbox_height > 0) {
                    cv::Rect roi_rect(top_left.x, top_left.y,
                                      bottom_right.x - top_left.x,
                                      bottom_right.y - top_left.y);

                    // Ensure ROI is within image bounds
                    roi_rect &= cv::Rect(0, 0, display.cols, display.rows);

                    if (roi_rect.area() > 0) {
                        cv::Mat roi = display(roi_rect);
                        cv::Mat colored_rect(roi.size(), roi.type(), light_navy);
                        double alpha = 0.12; // Subtle overlay
                        cv::addWeighted(colored_rect, alpha, roi, 1.0 - alpha, 0, roi);
                    }
                }

                // 2. Draw main bounding box border with rounded appearance
                int border_thickness = std::max(2, std::min(4, bbox_width / 50)); // Adaptive thickness
                cv::rectangle(display, top_left, bottom_right, navy_blue, border_thickness);

                // 3. Add corner markers - original style
                int corner_size = std::min(8, bbox_width / 4);  // Adapt corner size to bbox
                int corner_thickness = 3;

                if (bbox_width > 30 && bbox_height > 30) {  // Only draw corners if bbox is large enough
                    // Top-left corner
                    cv::line(display,
                             cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                             cv::Point(static_cast<int>(x1) + corner_size, static_cast<int>(y1)),
                             navy_blue, corner_thickness);
                    cv::line(display,
                             cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                             cv::Point(static_cast<int>(x1), static_cast<int>(y1) + corner_size),
                             navy_blue, corner_thickness);

                    // Top-right corner
                    cv::line(display,
                             cv::Point(static_cast<int>(x2), static_cast<int>(y1)),
                             cv::Point(static_cast<int>(x2) - corner_size, static_cast<int>(y1)),
                             navy_blue, corner_thickness);
                    cv::line(display,
                             cv::Point(static_cast<int>(x2), static_cast<int>(y1)),
                             cv::Point(static_cast<int>(x2), static_cast<int>(y1) + corner_size),
                             navy_blue, corner_thickness);

                    // Bottom-left corner
                    cv::line(display,
                             cv::Point(static_cast<int>(x1), static_cast<int>(y2)),
                             cv::Point(static_cast<int>(x1) + corner_size, static_cast<int>(y2)),
                             navy_blue, corner_thickness);
                    cv::line(display,
                             cv::Point(static_cast<int>(x1), static_cast<int>(y2)),
                             cv::Point(static_cast<int>(x1), static_cast<int>(y2) - corner_size),
                             navy_blue, corner_thickness);

                    // Bottom-right corner
                    cv::line(display,
                             cv::Point(static_cast<int>(x2), static_cast<int>(y2)),
                             cv::Point(static_cast<int>(x2) - corner_size, static_cast<int>(y2)),
                             navy_blue, corner_thickness);
                    cv::line(display,
                             cv::Point(static_cast<int>(x2), static_cast<int>(y2)),
                             cv::Point(static_cast<int>(x2), static_cast<int>(y2) - corner_size),
                             navy_blue, corner_thickness);
                }

                // 4. Draw label and score at the BOTTOM of the bounding box
                std::string label_text;
                if(label >= 0 && label < static_cast<int>(COCO_CLASSES.size())) {
                    char score_buf[16];
                    std::snprintf(score_buf, sizeof(score_buf), "%.2f", score);
                    label_text = COCO_CLASSES[label] + ": " + std::string(score_buf);
                } else {
                    char score_buf[16];
                    std::snprintf(score_buf, sizeof(score_buf), "%.2f", score);
                    label_text = "class_" + std::to_string(label) + ": " + std::string(score_buf);
                }

                // Calculate text properties
                double font_scale = std::max(0.4, std::min(0.7, bbox_width / 200.0)); // Adaptive font size
                int text_thickness = std::max(1, static_cast<int>(font_scale * 2));
                int baseline = 0;
                cv::Size text_size = cv::getTextSize(label_text, cv::FONT_HERSHEY_SIMPLEX,
                                                    font_scale, text_thickness, &baseline);

                // Calculate text position at bottom of bbox
                int text_margin = 2;
                int text_bg_height = text_size.height + 2 * text_margin;
                int text_y_pos = bottom_right.y + text_bg_height - text_margin;

                // Ensure text doesn't go beyond image bounds
                if (text_y_pos > display.rows) {
                    // If text would go beyond bottom, place it inside the bbox at the bottom
                    text_y_pos = bottom_right.y - text_margin;
                }

                // Calculate text background rectangle position
                cv::Point text_bg_top_left(top_left.x, text_y_pos - text_size.height - text_margin);
                cv::Point text_bg_bottom_right(top_left.x + text_size.width + 2 * text_margin, text_y_pos + text_margin);

                // Ensure text background is within image bounds
                text_bg_top_left.x = std::max(0, text_bg_top_left.x);
                text_bg_top_left.y = std::max(0, text_bg_top_left.y);
                text_bg_bottom_right.x = std::min(display.cols, text_bg_bottom_right.x);
                text_bg_bottom_right.y = std::min(display.rows, text_bg_bottom_right.y);

                // Draw text background with slight transparency
                cv::Mat text_roi = display(cv::Rect(text_bg_top_left, text_bg_bottom_right));
                cv::Mat text_bg(text_roi.size(), text_roi.type(), navy_blue);
                cv::addWeighted(text_bg, 0.85, text_roi, 0.15, 0, text_roi);

                // Add subtle border around text background
                cv::rectangle(display, text_bg_top_left, text_bg_bottom_right,
                              cv::Scalar(160, 40, 40), 1);

                // Draw the text in white with shadow effect for better readability
                cv::Point text_pos(top_left.x + text_margin, text_y_pos - text_margin);

                cv::putText(display, label_text,
                           cv::Point(text_pos.x + 1, text_pos.y + 1),
                           cv::FONT_HERSHEY_SIMPLEX, font_scale,
                           cv::Scalar(0, 0, 0), text_thickness + 1); // Black shadow

                cv::putText(display, label_text, text_pos,
                           cv::FONT_HERSHEY_SIMPLEX, font_scale,
                           white, text_thickness); // White text

            }

            // ---------- FPS ----------
            auto cur_time = std::chrono::high_resolution_clock::now();
            double fps = 1.0 / std::chrono::duration<double>(cur_time - prev_time).count();
            prev_time = cur_time;
            cv::putText(display, "FPS: " + std::to_string(static_cast<int>(fps)),
                       cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);

            // ---------- Display ----------
            cv::imshow("Real-Time Detection", display);
            if(cv::waitKey(1) == 27) break; // ESC
        }

        cap.release();
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "Erreur: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
