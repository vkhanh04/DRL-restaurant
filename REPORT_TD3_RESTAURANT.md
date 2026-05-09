# Báo Cáo Lý Thuyết Hệ Thống Điều Hướng Và Giao Hàng Trong Nhà Hàng Bằng Học Tăng Cường Sâu

## Tên đề tài

**Nghiên cứu và xây dựng hệ thống robot tự hành giao hàng trong môi trường nhà hàng mô phỏng ROS-Gazebo bằng học tăng cường sâu, với trọng tâm là thuật toán TD3 và đối sánh lý thuyết với nhóm thuật toán tối ưu chính sách kiểu trust-region/policy-optimization**

## Tóm tắt

Báo cáo này trình bày một hệ thống robot tự hành giao hàng hoạt động trong môi trường mô phỏng ROS-Gazebo, trong đó robot phải nhận hàng tại khu bếp, di chuyển đến các bàn được chỉ định, tránh va chạm với tường, bàn và người di chuyển, sau đó quay về bếp để tiếp tục vòng giao hàng. Hệ thống được xây dựng trên cơ sở cảm biến LiDAR 3D, robot vi sai Pioneer 3DX, môi trường mô phỏng Gazebo, và thuật toán học tăng cường sâu Twin Delayed Deep Deterministic Policy Gradient (TD3).

Về mặt học thuật, bài toán được mô hình hóa như một Markov Decision Process với không gian trạng thái liên tục, không gian hành động liên tục, hàm thưởng nhiều thành phần và ràng buộc an toàn trong môi trường động. Về mặt hệ thống, đề tài phát triển từ môi trường chuẩn `TD3.world` sang môi trường chuyên biệt `restaurant_20x20.world`, trong đó ngữ nghĩa của bài toán chuyển từ “đi đến mục tiêu và tránh vật cản” sang “nhặt hàng, giao hàng, quay lại bếp, và tương tác với tác nhân động”.

Một điểm cần nêu rõ ngay từ đầu là hiện trạng mã nguồn của dự án **đã hiện thực hóa TD3**, còn thuật ngữ `TPO` **không xuất hiện như một thuật toán riêng trong codebase tại thời điểm kiểm tra**. Vì vậy, trong báo cáo này, phần `TPO` được xử lý dưới dạng **khung so sánh lý thuyết với nhóm phương pháp tối ưu chính sách dựa trên trust region/proximal optimization**, tiêu biểu là TRPO/PPO, nhằm phục vụ phân tích khoa học và bảo vệ đồ án, chứ không được xem là thành phần đã được cài đặt đầy đủ trong hệ thống.

## 1. Bối cảnh và động cơ nghiên cứu

Robot phục vụ trong nhà hàng là một lớp bài toán tiêu biểu của robot di động trong không gian kín, nơi hệ thống phải đồng thời giải quyết các yêu cầu sau:

- điều hướng trong môi trường hẹp, nhiều chướng ngại vật tĩnh
- ứng xử an toàn trước tác nhân động như người đi lại
- tối ưu lộ trình và thứ tự tác vụ giao hàng
- duy trì hành vi ổn định trong điều kiện quan sát không hoàn hảo
- học hành vi mà không cần lập trình tay toàn bộ luật điều khiển

Các phương pháp điều hướng cổ điển như A*, DWA, potential field hoặc hệ quy tắc thủ công có ưu điểm về tính diễn giải, nhưng thường khó mở rộng khi môi trường thay đổi động, đặc biệt khi mục tiêu nhiệm vụ không chỉ là “đi tới điểm đích” mà còn bao gồm logic theo pha: lấy hàng, giao hàng, quay về bếp, bảo toàn tiến độ sau va chạm, và xử lý nhiều đơn hàng khác nhau.

Trong bối cảnh đó, học tăng cường sâu là một hướng phù hợp vì cho phép tác tử học trực tiếp chính sách điều khiển từ tương tác với môi trường. Trong các bài toán điều khiển liên tục, nhóm actor-critic off-policy như DDPG và TD3 thường được quan tâm vì:

- đầu ra điều khiển liên tục phù hợp với robot vi sai
- có thể tái sử dụng kinh nghiệm nhờ replay buffer
- thích hợp với huấn luyện quy mô lớn trong mô phỏng
- linh hoạt khi tích hợp hàm thưởng đa mục tiêu

## 2. Mục tiêu nghiên cứu

Đề tài đặt ra bốn mục tiêu chính:

1. Xây dựng một môi trường mô phỏng nhà hàng đủ giàu ngữ nghĩa để phản ánh bài toán giao hàng thực tế ở mức mô phỏng.
2. Thiết kế tác tử học tăng cường có khả năng học chính sách điều khiển liên tục từ dữ liệu LiDAR và thông tin mục tiêu.
3. Tổ chức bài toán giao hàng thành nhiều pha logic để chuyển từ bài toán điều hướng đơn đích sang bài toán tác vụ có trình tự.
4. Phân tích, đánh giá và so sánh về mặt lý thuyết giữa TD3 với các nhóm thuật toán tối ưu chính sách kiểu trust-region/proximal optimization.

## 3. Rà soát hiện trạng hệ thống sau các thay đổi mới

Phần này đặc biệt quan trọng vì báo cáo khoa học chỉ có giá trị khi mô tả đúng hệ thống thực tế đang chạy.

### 3.1. Những gì đã được hiện thực hóa trong mã nguồn

Qua kiểm tra codebase hiện tại, hệ thống có các thành phần chính sau:

- mô-đun huấn luyện `TD3/train_restaurant.py`
- mô-đun đánh giá `TD3/test_restaurant.py`
- môi trường tùy biến `TD3/restaurant_env.py`
- bộ nhớ kinh nghiệm `TD3/replay_buffer.py`
- launch file chạy headless `TD3/assets/multi_robot_scenario.launch`
- world chuẩn `catkin_ws/src/multi_robot_scenario/launch/TD3.world`
- world nhà hàng tùy biến `catkin_ws/src/multi_robot_scenario/launch/restaurant_20x20.world`
- node người di chuyển `catkin_ws/src/multi_robot_scenario/src/moving_humans.py`

### 3.2. Kết luận quan trọng về thuật toán

Kiểm tra toàn bộ repo cho thấy:

- có triển khai **TD3**
- không tìm thấy triển khai **TPO** như một thuật toán độc lập
- không thấy module `PPO` hay `TRPO` đang được huấn luyện trong pipeline hiện hành

Do đó:

- phần “thuật toán chạy thật trong hệ thống” phải được mô tả là **TD3**
- phần “TPO” nếu xuất hiện trong báo cáo cần ghi rõ là **khung tham chiếu lý thuyết**, không phải phần đã cài đặt

### 3.3. Những thay đổi hệ thống đã làm cho bài toán nhà hàng có ý nghĩa hơn

So với trạng thái gốc của repo, phiên bản hiện tại đã có các cải tiến logic đáng chú ý:

- robot luôn spawn lại tại khu bếp
- số lượng hộp giao hàng giảm từ 6 xuống 3 để giảm độ khó huấn luyện
- mỗi hộp được gán ngẫu nhiên cho một bàn trong mỗi episode
- va chạm với hộp mục tiêu ở cự ly gần được hiểu là thao tác nhặt hộp hợp lệ
- sau va chạm với tường hoặc vật cản, robot không làm mất tiến độ các đơn đã giao
- bàn được tô màu theo trạng thái: thường, đã gán, đã giao xong
- người di chuyển được điều khiển bởi node riêng và hiển thị trên RViz
- launch mặc định chạy headless để giảm chi phí tài nguyên khi train dài

### 3.4. Những bất đồng logic hoặc kỹ thuật vẫn còn tồn tại

Hệ thống hiện tại đã nhất quán hơn trước, nhưng vẫn còn một số điểm cần nêu trong báo cáo:

- `README.md` còn lưu nhiều lệnh và tên file cũ như `train_velodyne_td3.py`, `test_velodyne_td3.py`, `DRL-robot-navigation`, không khớp với pipeline hiện tại.
- constructor của `GazeboEnv` tự khởi động `roscore` và `roslaunch` bằng `subprocess.Popen`. Cách này tiện cho chạy đơn, nhưng không lý tưởng cho thí nghiệm quy mô lớn, chạy nhiều tiến trình, hoặc tái lập chặt chẽ.
- vòng huấn luyện hiện vẫn là script đơn khối, chưa được tách thành cấu hình thí nghiệm, seed management đầy đủ, và logging chuẩn hóa cho nghiên cứu so sánh nghiêm ngặt.
- hệ thống chưa có baseline thứ hai được cài thật trong repo. Vì vậy mọi so sánh với TPO/TRPO/PPO tại thời điểm này chỉ là so sánh lý thuyết, chưa phải so sánh thực nghiệm đối chứng.

Những điểm trên không làm hệ thống vô dụng; ngược lại, chúng chỉ ra ranh giới rõ giữa một nguyên mẫu nghiên cứu tốt và một framework thực nghiệm hoàn chỉnh.

## 4. Mô hình bài toán

### 4.1. Phát biểu bài toán

Robot phục vụ trong nhà hàng phải thực hiện chuỗi hành vi:

1. khởi đầu trong khu bếp
2. xác định và tiếp cận hộp hàng cần lấy
3. sau khi “nhặt” hộp, điều hướng đến bàn được gán cho hộp đó
4. hoàn tất giao hàng
5. quay lại khu bếp
6. lặp lại cho đến khi hoàn tất toàn bộ số đơn trong episode

Trong suốt quá trình đó, robot phải tránh:

- va chạm với tường
- va chạm với cạnh bàn
- va chạm với người di chuyển
- mắc kẹt do điều khiển không ổn định

### 4.2. Mô hình MDP

Bài toán được mô hình hóa thành Markov Decision Process:

- **Trạng thái** `s_t`: gồm 36 tia LiDAR đã lượng tử hóa và 4 đặc trưng robot-mục tiêu gồm khoảng cách chuẩn hóa, góc lệch mục tiêu, vận tốc tuyến tính và vận tốc góc ở bước trước.
- **Hành động** `a_t`: hai giá trị liên tục, tương ứng với vận tốc tuyến tính và vận tốc quay.
- **Chuyển trạng thái**: do Gazebo và plugin robot quyết định theo vật lý mô phỏng.
- **Thưởng** `r_t`: kết hợp giữa thưởng đạt mục tiêu pha, phạt va chạm, thưởng tiến về trước, phạt quay nhiều và phạt tiến quá gần vật cản.
- **Kết thúc episode**: khi toàn bộ đơn hàng đã giao xong và robot trở về hoàn tất chu trình.

### 4.3. Phân pha nhiệm vụ

Một cải tiến quan trọng của hệ thống là chia bài toán thành ba pha logic:

- `GO_TO_BOX`: đến vị trí hộp hàng
- `GO_TO_TABLE`: mang hàng tới bàn đích
- `RETURN_KITCHEN`: quay về bếp để nhận lượt giao tiếp theo

Phân pha giúp bài toán bớt mơ hồ hơn so với cách đặt một mục tiêu chung duy nhất. Nó tạo điều kiện để:

- thay đổi ngưỡng đạt mục tiêu theo ngữ cảnh
- thay đổi mức exploration noise theo pha
- giải thích trạng thái của robot rõ ràng hơn
- trực quan hóa mục tiêu tốt hơn trên RViz

## 5. Môi trường mô phỏng

## 5.1. Môi trường `TD3.world`

`TD3.world` là môi trường gần với bài toán điều hướng học tăng cường gốc của repo nguồn. Các đặc trưng chính:

- không gian kín với nhiều tường và chướng ngại
- có các thành phần động như rotating wall
- có nhiều hộp `cardboard_box_0..5`
- nhiệm vụ thiên về học điều hướng tránh vật cản trong môi trường liên tục

Vai trò khoa học của `TD3.world` trong đề tài này là:

- làm môi trường tham chiếu, thể hiện nguồn gốc của hệ thống
- chứng minh cấu trúc actor-critic TD3 ban đầu phù hợp với điều hướng liên tục
- cung cấp cơ sở để phát triển sang bài toán nhà hàng phức tạp hơn

Nói cách khác, `TD3.world` là môi trường “bài toán nền”, còn `restaurant_20x20.world` là môi trường “bài toán ứng dụng”.

## 5.2. Môi trường `restaurant_20x20.world`

`restaurant_20x20.world` là trung tâm của đề tài. Đây là môi trường nhà hàng 20x20 đã được gán nghĩa tác vụ rõ ràng:

- có khu bếp ở góc trái dưới
- có tập các bàn chia thành nhiều vùng chức năng như single, couple, banquet, meeting
- có 3 hộp hàng hoạt động `cardboard_box_0..2`
- có 3 người di chuyển `person_1..3`
- robot spawn ở vị trí bếp với hướng cố định

Không chỉ là một bản đồ, môi trường này đã được “ngữ nghĩa hóa” theo yêu cầu nghiên cứu:

- hộp hàng nằm trong bếp và được sinh ngẫu nhiên
- mỗi hộp gắn với một bàn đích ngẫu nhiên
- bàn có điểm tiếp cận riêng thay vì dùng tâm bàn, nhờ đó điều khiển hợp lý hơn
- người di chuyển theo waypoint loop làm tăng tính động của môi trường

## 5.3. Tính động của môi trường

Trong các đề tài robot phục vụ, việc chỉ huấn luyện trên môi trường tĩnh là chưa đủ. Sự xuất hiện của `moving_humans.py` mang ý nghĩa nghiên cứu đáng kể:

- bổ sung tác nhân động không tuân theo chính sách của robot
- tạo ra nhiễu chuyển động mang tính thực tế hơn
- buộc chính sách học phải cân bằng giữa tiến độ giao hàng và an toàn

Đây là bước chuyển từ “navigation benchmark” sang “service robotics scenario”.

## 6. Thuật toán TD3 và lý do lựa chọn

### 6.1. Từ DDPG đến TD3

DDPG là một thuật toán actor-critic off-policy nổi bật cho điều khiển liên tục, nhưng thường gặp các vấn đề:

- overestimation bias ở critic
- cập nhật actor quá nhanh theo critic chưa ổn định
- độ nhạy cao với sai số xấp xỉ hàm

TD3 được đề xuất để khắc phục các vấn đề đó thông qua ba cơ chế cốt lõi:

- **clipped double Q-learning**: dùng hai critic và lấy giá trị nhỏ hơn
- **delayed policy updates**: cập nhật actor chậm hơn critic
- **target policy smoothing**: thêm nhiễu nhỏ lên action mục tiêu khi tính target Q

### 6.2. Cấu trúc TD3 trong hệ thống

Trong mã nguồn hiện tại:

- actor gồm ba lớp fully connected `800 -> 600 -> action`
- critic gồm hai nhánh Q song song
- replay buffer dùng để lấy mẫu ngẫu nhiên minibatch
- soft target update dùng hệ số `tau = 0.005`
- policy update delay là `policy_freq = 2`

### 6.3. Vì sao TD3 phù hợp với đề tài

TD3 phù hợp với robot phục vụ trong đề tài vì:

- bài toán có hành động liên tục
- cần tái sử dụng dữ liệu tương tác vì mô phỏng Gazebo vẫn tốn thời gian
- môi trường có nhiễu và va chạm giả nếu critic không đủ ổn định
- bài toán nhiều pha đòi hỏi actor không được dao động mạnh giữa các chính sách cục bộ

### 6.4. Hàm thưởng và học hành vi đa mục tiêu

Hàm thưởng của hệ thống không chỉ tối ưu một tiêu chí duy nhất. Nó kết hợp:

- thưởng lớn khi nhặt hộp thành công
- thưởng lớn hơn khi giao bàn thành công
- thưởng trung gian khi quay bếp hoặc hoàn tất chu trình
- phạt nặng khi va chạm
- thưởng nhỏ cho chuyển động tiến về trước
- phạt quay quá nhiều hoặc đi sát vật cản

Đây là thiết kế thưởng mang tính thực dụng. Nó không thuần lý thuyết, nhưng phản ánh đúng tinh thần của nhiều đồ án robot: dùng reward shaping để giảm độ khó học trong môi trường vật lý phức tạp.

## 7. Phần “TPO” trong báo cáo nên hiểu như thế nào

Vì repo hiện không có một thuật toán `TPO` riêng, cần trình bày trung thực như sau:

> Trong phạm vi hiện thực hóa của hệ thống, thuật toán được triển khai và dùng để huấn luyện là TD3. Thuật ngữ TPO trong báo cáo được dùng theo nghĩa tham chiếu tới họ thuật toán tối ưu chính sách dựa trên trust-region/proximal optimization, với TRPO/PPO là các đại diện điển hình trong văn liệu.

### 7.1. Tại sao vẫn nên có phần này trong báo cáo

Phần so sánh với TPO/TRPO/PPO có giá trị vì:

- giúp đặt TD3 vào bức tranh chung của học tăng cường hiện đại
- giải thích tại sao đề tài chọn off-policy thay vì on-policy
- tạo chiều sâu lý thuyết cho báo cáo trước hội đồng
- mở đường cho hướng nghiên cứu tiếp theo: cài baseline đối chứng

### 7.2. Khác biệt bản chất giữa TD3 và nhóm trust-region/proximal policy optimization

So sánh ở mức nguyên lý:

- TD3 là **off-policy deterministic actor-critic**, dùng replay buffer và học từ dữ liệu cũ.
- TRPO/PPO là **on-policy stochastic policy optimization**, thường yêu cầu rollout mới theo policy hiện tại.
- TD3 có lợi về hiệu quả mẫu trong môi trường mô phỏng đắt đỏ.
- PPO/TRPO thường đơn giản hơn trong khâu ổn định chính sách và được dùng rộng rãi cho benchmark on-policy.

### 7.3. Nhận định cho bài toán nhà hàng

Với môi trường nhà hàng hiện tại, TD3 có lợi thế rõ ở các điểm:

- hành động liên tục
- cần train dài trong Gazebo
- có khả năng tận dụng replay buffer
- thích hợp khi môi trường phải mô phỏng vật lý và sensor liên tục

Tuy nhiên, nhóm trust-region/proximal optimization cũng có các ưu điểm lý thuyết:

- tối ưu chính sách theo ràng buộc cập nhật thận trọng hơn
- thường dễ phân tích hơn về độ ổn định chính sách
- có thể là baseline tốt nếu sau này nhóm muốn so sánh thực nghiệm công bằng

## 8. Kiến trúc hệ thống phần mềm

Kiến trúc của hệ thống có thể mô tả theo chuỗi:

1. `train_restaurant.py` khởi tạo `GazeboEnv`
2. `GazeboEnv` khởi chạy `roscore` và `roslaunch`
3. launch file nạp `restaurant_20x20.world`, robot Pioneer 3DX, và node `moving_humans.py`
4. robot nhận dữ liệu `/velodyne_points`, `/r1/odom`, `/gazebo/model_states`
5. environment xây dựng trạng thái, tính reward, xác định phase, và phát hành marker RViz
6. TD3 chọn hành động, gửi `/r1/cmd_vel`, ghi trải nghiệm vào replay buffer và cập nhật mạng

Kiến trúc này tuy đơn giản nhưng gắn kết chặt giữa ba lớp:

- lớp mô phỏng vật lý
- lớp wrapper môi trường học tăng cường
- lớp học chính sách

## 9. Thiết kế quan sát và điều khiển

### 9.1. Quan sát

State hiện tại có 40 chiều:

- 36 giá trị LiDAR đã lượng tử hóa
- 1 khoảng cách đến mục tiêu chuẩn hóa
- 1 góc lệch so với hướng robot
- 2 thành phần hành động trước

Thiết kế này hợp lý vì:

- LiDAR cung cấp thông tin local obstacle avoidance
- cặp khoảng cách-góc đóng vai trò thông tin mục tiêu mức cao
- hành động trước giúp policy ổn định hơn ở môi trường có quán tính điều khiển

### 9.2. Điều khiển

Action gồm:

- vận tốc tuyến tính
- vận tốc góc

Trong thực thi, thành phần tuyến tính được scale từ đầu ra `[-1, 1]` của actor về miền phù hợp cho robot vi sai. Đây là lựa chọn tiêu chuẩn cho continuous control.

## 10. Thiết kế nhiệm vụ nhiều pha trong môi trường nhà hàng

Một trong những đóng góp thực hành đáng kể của hệ thống là chuyển từ bài toán “đi tới goal duy nhất” sang “nhiệm vụ phân pha”. Ý nghĩa của cách thiết kế này như sau:

- giảm độ mơ hồ của mục tiêu tại từng thời điểm
- làm cho reward shaping có ý nghĩa hơn
- cho phép trực quan hóa tiến trình dễ hiểu hơn
- giúp giảng giải với hội đồng tốt hơn vì robot không còn là tác tử chỉ đi ngẫu nhiên theo điểm đích

Ví dụ:

- ở pha `GO_TO_BOX`, vùng va chạm gần hộp được diễn giải là pickup hợp lệ
- ở pha `GO_TO_TABLE`, mục tiêu là điểm tiếp cận bên cạnh bàn, không phải tâm bàn
- ở pha `RETURN_KITCHEN`, nếu robot va chạm thì có thể respawn ở bếp mà không mất tiến độ đã giao

Những cơ chế này làm tăng tính “đúng nghiệp vụ” cho bài toán giao hàng.

## 11. Trực quan hóa và khả năng diễn giải

Đây là điểm mạnh rất nên nhấn mạnh trong báo cáo bảo vệ:

- bàn thường được hiển thị bằng chấm đen
- bàn đã được gán đơn bằng chấm xanh dương
- bàn đã giao xong bằng chấm xanh lá
- số bàn hiển thị phía trên marker
- hộp đang chờ lấy có nhãn rõ ràng
- người di chuyển có marker riêng
- trạng thái tiến độ được rút gọn còn số bàn còn lại

Ý nghĩa khoa học của phần trực quan hóa không chỉ là “đẹp mắt”. Nó cho phép:

- kiểm tra định tính chính sách học được
- phát hiện bất đồng logic giữa state và task
- xác minh mapping giữa box và table
- hỗ trợ debug reward shaping và phase transition

## 12. Cơ chế ngẫu nhiên hóa và giá trị đối với huấn luyện

Trong các phiên bản trước, việc các hộp và bàn có cấu hình lặp lại khiến mô hình dễ học lệch theo mẫu. Phiên bản mới đã cải thiện bằng cách:

- chọn ngẫu nhiên 3 bàn từ tập 43 bàn
- sinh vị trí ngẫu nhiên cho 3 hộp trong bếp
- xoay ngẫu nhiên góc yaw của từng hộp

Ngẫu nhiên hóa như vậy có hai tác dụng:

- giảm overfitting vào một bố cục duy nhất
- tăng khả năng học chính sách dựa trên nguyên lý, không chỉ ghi nhớ đường đi

## 13. Phân tích ưu điểm và hạn chế của hệ thống

### 13.1. Ưu điểm

- bài toán đã được nâng từ navigation đơn giản lên service task có ngữ nghĩa
- dùng TD3 phù hợp với continuous control và train dài trong mô phỏng
- có cơ chế bảo toàn tiến độ sau va chạm, giảm lãng phí thời gian train
- có tác nhân động là người di chuyển
- có trực quan hóa tốt cho box, table, people, và phase
- môi trường đã có randomization cơ bản

### 13.2. Hạn chế

- chưa có baseline thực nghiệm thứ hai để so sánh định lượng
- chưa có đánh giá thống kê nhiều seed trong cùng cấu hình
- reward shaping còn mang tính kinh nghiệm
- reset bằng `reset_world` và respawn trong constructor vẫn là thiết kế thiên về nguyên mẫu
- README và tài liệu vận hành chưa đồng bộ hoàn toàn với code mới

## 14. Đề xuất tiêu chí đánh giá thực nghiệm

Nếu nhóm muốn phát triển tiếp thành báo cáo hoàn chỉnh hơn, nên đo ít nhất các chỉ số sau:

- tỷ lệ hoàn tất đủ 3 đơn trong một episode
- số lần va chạm trên mỗi episode
- số bước trung bình để giao xong một hộp
- tổng reward trung bình
- thời gian wall-clock để đạt mức hiệu năng mục tiêu
- độ ổn định giữa nhiều seed khác nhau

Ngoài ra nên chạy so sánh theo hai môi trường:

- `TD3.world`: để đánh giá năng lực điều hướng nền
- `restaurant_20x20.world`: để đánh giá bài toán ứng dụng cuối cùng

## 15. Gợi ý cấu trúc trình bày trước hội đồng

Một bố cục chặt và dễ thuyết phục có thể là:

1. Bối cảnh robot phục vụ và bài toán giao hàng trong môi trường kín.
2. Hạn chế của điều hướng truyền thống khi môi trường động và nhiệm vụ nhiều pha.
3. Lý do chọn học tăng cường sâu và TD3 cho điều khiển liên tục.
4. Thiết kế hai môi trường `TD3.world` và `restaurant_20x20.world`.
5. Mô hình MDP, state, action, reward, phase transition.
6. Kiến trúc huấn luyện và cơ chế randomization.
7. Trực quan hóa, tác nhân động và cơ chế bảo toàn tiến độ sau va chạm.
8. Đánh giá kết quả, hạn chế, và hướng phát triển sang baseline kiểu PPO/TRPO.

## 16. Hướng phát triển tiếp theo

Các hướng phát triển có giá trị nghiên cứu thực sự gồm:

- cài thêm PPO hoặc TRPO làm baseline on-policy
- chuẩn hóa experiment config bằng YAML hoặc argparse
- lưu checkpoint và log theo seed để phân tích thống kê
- thêm curriculum learning: từ ít người, ít bàn đến nhiều người, nhiều bàn
- thêm perception noise để tiến gần hơn môi trường thực
- xem xét multi-objective reward hoặc constrained RL cho an toàn

## 17. Kết luận

Xét trên hiện trạng mã nguồn sau các thay đổi mới, dự án đã vượt khỏi phạm vi của một bài toán điều hướng robot đơn thuần và trở thành một hệ thống mô phỏng giao hàng trong nhà hàng có cấu trúc nhiệm vụ rõ ràng, có môi trường động, có trực quan hóa diễn giải được, và có chính sách điều khiển liên tục học bằng TD3.

Về mặt khoa học, đóng góp chính của hệ thống không nằm ở việc đề xuất một thuật toán học tăng cường mới, mà ở chỗ:

- chuyển đổi thành công từ benchmark navigation sang bài toán service robotics có ngữ nghĩa
- thiết kế môi trường và logic tương tác đủ phức tạp để phản ánh nghiệp vụ giao hàng
- điều chỉnh TD3 để hoạt động ổn định hơn trong mô phỏng Gazebo nhiều pha
- xây dựng được nền tảng phù hợp để so sánh thêm với các thuật toán policy optimization trong nghiên cứu tiếp theo

Nếu được trình bày đúng cách, đây là một đồ án có giá trị thực hành cao, có nền tảng lý thuyết vững, và có dư địa phát triển thành một nghiên cứu mạnh hơn ở giai đoạn sau.

## Tài liệu tham khảo

1. Scott Fujimoto, Herke van Hoof, David Meger. *Addressing Function Approximation Error in Actor-Critic Methods*. arXiv:1802.09477. https://arxiv.org/abs/1802.09477
2. Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, Daan Wierstra. *Continuous Control with Deep Reinforcement Learning*. arXiv:1509.02971. https://arxiv.org/abs/1509.02971
3. John Schulman, Sergey Levine, Pieter Abbeel, Michael Jordan, Philipp Moritz. *Trust Region Policy Optimization*. ICML 2015, PMLR 37:1889-1897. https://proceedings.mlr.press/v37/schulman15.html
4. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347. https://arxiv.org/abs/1707.06347
5. Richard S. Sutton, Andrew G. Barto. *Reinforcement Learning: An Introduction*. Second Edition, MIT Press, 2018. https://mitpress.mit.edu/9780262039246/reinforcement-learning/

## Phụ lục A. Ghi chú trung thực học thuật

Để tránh sai lệch khi nộp báo cáo hoặc trình bày trước hội đồng, cần thống nhất cách diễn đạt sau:

- Không phát biểu rằng dự án “đã cài đặt TPO” nếu trong repo chưa có mã huấn luyện TPO tương ứng.
- Có thể phát biểu rằng dự án “sử dụng TD3 làm thuật toán chính và đối chiếu lý thuyết với nhóm thuật toán policy optimization/trust-region”.
- Nếu sau này nhóm cài thêm PPO/TRPO, khi đó mới nên chuyển từ so sánh lý thuyết sang so sánh thực nghiệm.
