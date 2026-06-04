import pandas as pd  # thư viện để xử lý dữ liệu dạng bảng
import matplotlib.pyplot as plt  # thư viện để vẽ biểu đồ

from sklearn.datasets import load_iris  # thư viện để tải dataset Iris có sẵn
from sklearn.model_selection import train_test_split  # thư viện để chia dữ liệu thành train/test
from sklearn.ensemble import RandomForestClassifier  # thư viện để xây dựng mô hình Random Forest
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # thư viện để đánh giá mô hình


# 1. Tải dữ liệu Iris
iris = load_iris()  # tải bộ dữ liệu Iris có sẵn trong sklearn

X = iris.data  # lấy dữ liệu đặc trưng, gồm 4 cột: chiều dài/rộng đài hoa và cánh hoa
y = iris.target  # lấy nhãn thật của từng mẫu hoa

df = pd.DataFrame(X, columns=iris.feature_names)  # chuyển dữ liệu X thành DataFrame để dễ quan sát
df["Label"] = y  # thêm cột nhãn thật vào DataFrame

print("5 dòng đầu của dữ liệu:")
print(df.head())  # in 5 dòng đầu tiên của dataset

print("\nTên các lớp hoa:")
print(iris.target_names)  # in tên các loài hoa trong dataset


# 2. Chia dữ liệu thành tập train và tập test
X_train, X_test, y_train, y_test = train_test_split(
    X,                  # dữ liệu đặc trưng
    y,                  # nhãn thật
    test_size=0.2,      # 20% dữ liệu dùng để test, 80% dùng để train
    random_state=42,    # giúp kết quả chia dữ liệu cố định mỗi lần chạy
    stratify=y          # giữ tỉ lệ các lớp trong train/test giống dữ liệu ban đầu
)

print("\nKích thước tập train:", X_train.shape)
print("Kích thước tập test:", X_test.shape)


# 3. Tạo mô hình Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,       # số lượng cây Decision Tree trong rừng
    criterion="gini",       # tiêu chí chia nhánh; có thể dùng "gini" hoặc "entropy"
    max_depth=None,         # độ sâu tối đa của mỗi cây; None nghĩa là cây có thể phát triển tự do
    min_samples_split=2,    # số mẫu tối thiểu để một node được chia tiếp
    min_samples_leaf=1,     # số mẫu tối thiểu ở mỗi node lá
    max_features="sqrt",    # mỗi lần chia node, chỉ xét ngẫu nhiên một số đặc trưng
    bootstrap=True,         # dùng lấy mẫu ngẫu nhiên có hoàn lại để tạo dữ liệu cho từng cây
    random_state=42         # giúp kết quả ổn định mỗi lần chạy
)

# Lưu ý:
# Random Forest là tập hợp nhiều Decision Tree.
# Mỗi cây được train trên một phần dữ liệu ngẫu nhiên.
# Khi dự đoán, các cây cùng bỏ phiếu để đưa ra kết quả cuối cùng.
# Random Forest không bắt buộc phải chuẩn hóa dữ liệu như KNN hoặc SVM.


# 4. Huấn luyện mô hình Random Forest
rf_model.fit(X_train, y_train)
# Mô hình sẽ tạo nhiều cây Decision Tree.
# Mỗi cây học từ một tập dữ liệu bootstrap khác nhau.
# Các cây sẽ học các quy luật phân loại khác nhau trong dữ liệu.


# 5. Dự đoán trên tập test
y_pred = rf_model.predict(X_test)
# dùng Random Forest đã học để dự đoán nhãn cho tập test


# 6. Đánh giá mô hình
accuracy = accuracy_score(y_test, y_pred)
# so sánh nhãn dự đoán y_pred với nhãn thật y_test để tính độ chính xác

print("\nAccuracy của mô hình Random Forest:")
print(accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# ma trận nhầm lẫn cho biết mô hình dự đoán đúng/sai ở từng lớp

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))
# báo cáo gồm precision, recall, f1-score cho từng lớp hoa


# 7. Xem độ quan trọng của từng đặc trưng
feature_importances = rf_model.feature_importances_
# feature_importances_ cho biết đặc trưng nào đóng góp nhiều hơn vào việc dự đoán

importance_df = pd.DataFrame({
    "Feature": iris.feature_names,
    "Importance": feature_importances
})

importance_df = importance_df.sort_values(by="Importance", ascending=False)
# sắp xếp đặc trưng theo mức độ quan trọng giảm dần

print("\nĐộ quan trọng của từng đặc trưng:")
print(importance_df)


# 8. Vẽ biểu đồ độ quan trọng đặc trưng
plt.figure(figsize=(8, 5))
plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Đặc trưng")
plt.ylabel("Mức độ quan trọng")
plt.title("Feature Importance trong Random Forest")
plt.xticks(rotation=30)
plt.grid(axis="y")
plt.show()


# 9. Dự đoán một mẫu mới
new_sample = [[5.1, 3.5, 1.4, 0.2]]
# tạo một mẫu hoa mới gồm 4 đặc trưng:
# sepal length, sepal width, petal length, petal width

prediction = rf_model.predict(new_sample)
# dự đoán lớp của mẫu hoa mới

print("\nMẫu mới được dự đoán là:")
print(iris.target_names[prediction[0]])
# prediction[0] là nhãn dạng số
# iris.target_names[prediction[0]] chuyển nhãn số thành tên loài hoa