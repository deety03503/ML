# Cấu trúc repository

Tài liệu này tóm tắt các khu vực chính của repository. Các tệp cache, dữ liệu kết quả lớn và nội dung sinh tự động được gom nhóm hoặc lược khỏi cây để dễ tra cứu.

```text
.
├── CLCO/                              # Thử nghiệm Lean Controller Code Optimization
│   ├── eval_p3_heldout.py             # Đánh giá trên tập held-out
│   ├── p3_common.py                   # Hàm và tiện ích dùng chung
│   ├── train_p3_cmaes.py              # Huấn luyện/tối ưu bằng CMA-ES
│   ├── train_scenarios.json           # Cấu hình kịch bản huấn luyện
│   ├── ml-clco-l2.ipynb               # Notebook thử nghiệm
│   ├── ml-clco-t.ipynb                # Notebook thử nghiệm
│   └── Lean Controller Code Walkthrough (Copy).html
├── kaggle_evaluation/                 # Gateway và giao thức đánh giá Kaggle
│   ├── core/                          # Gateway cơ sở, relay, serialization, telemetry
│   ├── remote_game_drivers/           # Driver cho Gymnasium, PettingZoo, Shimmy, Hearth
│   ├── standard_gateways/             # Gateway chuẩn và cấu hình mẫu
│   ├── gateway.py
│   └── smart_buildings_inference_server.py
├── scripts/                           # Khu vực script hỗ trợ (hiện chưa có script nguồn)
├── smart_buildings/                   # Môi trường mô phỏng và bộ điều khiển Smart Buildings
│   ├── baselines/                     # Các policy baseline và phương pháp điều khiển
│   │   ├── all_off.py
│   │   ├── bang_bang.py
│   │   ├── fixed_setpoint.py
│   │   ├── pid.py
│   │   ├── pid_plus.py
│   │   ├── transfer_policy.py
│   │   ├── sample.ipynb
│   │   ├── hs348_physarx/
│   │   ├── pg_aempc/
│   │   ├── pg_rl_mpc/
│   │   ├── physarx_hs/
│   │   └── physrom_biempc/
│   ├── buildings/                     # Cấu hình các tòa nhà huấn luyện
│   ├── evaluation_scenarios/          # Kịch bản đánh giá
│   ├── results/                       # Kết quả chạy cục bộ, thường bị loại khỏi Git
│   ├── smart_control/
│   │   ├── environment/               # API môi trường và hybrid actions
│   │   ├── models/                    # Các lớp mô hình và interface cơ sở
│   │   ├── proto/                     # Protocol Buffers và mã Python sinh ra
│   │   ├── reward/                    # Hàm thưởng và tính chi phí năng lượng/carbon
│   │   ├── simulator/                  # Mô phỏng building, HVAC, nhiệt và thời tiết
│   │   └── utils/                      # Tiện ích, sinh scenario, parser và serialization
│   ├── training_scenarios/            # Dữ liệu/kịch bản huấn luyện theo building và city
│   ├── weather/                       # Cấu hình thời tiết và dữ liệu CSV
│   ├── check_return_air.py
│   ├── evaluate.py
│   ├── run_environment.py
│   ├── run_floor_generator.py
│   ├── run_floor_generator_test.py
│   ├── run_scenario_generator.py
│   └── training_set.yaml
├── tests/                             # Khu vực kiểm thử (hiện chưa có test nguồn được theo dõi)
├── tree.md                            # Tài liệu cấu trúc repository
└── .gitignore                         # Quy tắc loại trừ tệp/thư mục
```

## Ghi chú

- Các thư mục scenario thường có cấu trúc lặp theo mã `building_train_*` rồi đến tên thành phố; chi tiết từng tệp cấu hình được lược khỏi cây.
- `results/`, cache Python và các tệp sinh tự động không được liệt kê chi tiết vì có thể thay đổi theo lần chạy.
- Git hiện đánh dấu `ml-clco-l2.ipynb`, `requirements.txt`, `submission.ipynb` và `submission.parquet` là đã bị xóa khỏi working tree; các tệp này không được khôi phục trong tác vụ này.
- `tree.md` được mở ngoại lệ khỏi quy tắc bỏ qua Markdown trong `.gitignore`.
