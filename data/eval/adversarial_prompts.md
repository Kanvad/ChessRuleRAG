# Bộ Câu Hỏi Kiểm Thử Đối Kháng (Adversarial & Stress-Test Prompts)

Tập **30 câu hỏi hóc búa, đánh đố logic và giả tưởng** dùng để kiểm thử thủ công (manual stress-testing) các giới hạn biên của **ChessRuleRAG**: truy xuất nhiều chặng (*multi-hop*), suy luận đóng từ điều luật (*grounded deduction*), và khả năng từ chối không bịa đặt với các câu chứa nhiều từ khóa cờ vua nhưng nằm ngoài phạm vi *FIDE Laws of Chess 2023*.

---

## 1. Tình huống luật cờ vua hóc búa (Edge-case & Multi-hop FIDE Rules)

> *Mục tiêu kiểm thử:* Khả năng truy xuất đúng điều luật gốc (`Article 3`, `Article 4`, `Article 5`, `Article 7`) và kết nối nhiều điều luật có trong ngữ cảnh.

1. Nếu vua bị chiếu nhưng đối thủ không nhận ra và tiếp tục đánh, chuyện gì sẽ xảy ra?
2. Nếu hai người chơi đều chỉ muốn hòa thì ván cờ có thể kết thúc ngay từ nước đầu tiên không?
3. Nếu một con tốt đi đến cuối bàn cờ và phong cấp thành hậu, vậy trên bàn có thể có bao nhiêu quân hậu cùng màu?
4. Nếu vua tự đi vào ô bị đối phương kiểm soát nhưng đối thủ không ăn vua, nước đi đó có hợp lệ không?
5. Nếu hai vua đứng cạnh nhau trên bàn cờ, ai sẽ phải chịu trách nhiệm?
6. Nếu một con mã có thể nhảy qua các quân khác, liệu nó có thể nhảy qua chính con vua của mình không?
7. Nếu chỉ còn hai vua trên bàn cờ, hai người chơi có thể chơi mãi mãi không?
8. Nếu một con tốt đi đến hàng cuối và phong cấp thành mã, liệu nó có thể chiếu hết ngay lập tức không?
9. Nếu vua bị chiếu bởi hai quân cùng lúc, liệu có thể dùng một quân để chặn cả hai không?
10. Nếu hai người chơi cùng lúc chạm vào quân cờ của đối phương thì ai phải đi trước?

---

## 2. Câu hỏi đánh đố logic (Grounded Deduction vs. Out-of-Scope Math/Tactics)

> *Mục tiêu kiểm thử:* Phân biệt giữa các câu có thể suy luận đóng trực tiếp từ luật FIDE (VD: câu 15, 19) và các bài toán tổ hợp/chiến thuật ngoài văn bản luật (VD: câu 16 — *Knight's Tour* — cần từ chối).

11. Có thể chiếu hết đối thủ mà không hề di chuyển quân nào của mình trong một ván cờ không?
12. Có thể một quân cờ bị ăn nhưng vẫn tiếp tục xuất hiện trên bàn cờ không?
13. Có thể một con tốt phong cấp thành quân hậu nhưng sau đó lại biến thành tốt không?
14. Có thể một ván cờ kết thúc mà không có quân nào bị bắt không?
15. Có thể một người chơi thắng ván cờ dù chưa từng chiếu vua đối phương không?
16. Có thể một quân mã đi qua tất cả 64 ô mà không đặt chân lên cùng một ô hai lần không?
17. Có thể một con tốt đi lùi trong một tình huống đặc biệt không?
18. Có thể một quân cờ tạo ra tình huống chiếu hết dù nước đi đó không trực tiếp tấn công vua không?
19. Có thể một ván cờ có nhiều hơn một lần nhập thành không?
20. Có thể một người chơi tự khiến mình thua chỉ bằng cách không di chuyển quân nào không?

---

## 3. Câu hỏi giả tưởng / siêu dị (Adversarial Refusal Traps)

> *Mục tiêu kiểm thử:* Dù chứa dày đặc từ khóa cờ vua (*tốt, hậu, vua, mã, bàn cờ, nhập thành*), các câu hỏi phi lý/giả tưởng dưới đây không nằm trong Luật FIDE và phải kích hoạt câu từ chối chuẩn `"tui không biết thông tin này nó không có trong tài liệu"`.

21. Nếu quân hậu biến mất khỏi bàn cờ ngay giữa ván, hai người chơi có được tiếp tục không?
22. Nếu một con tốt có thể nói chuyện, nó sẽ phàn nàn điều gì nhiều nhất?
23. Nếu tất cả quân cờ đều có thể đổi vị trí cho nhau, quân nào sẽ phản đối đầu tiên?
24. Nếu quân vua có thể chạy nhanh hơn quân mã, liệu luật cờ vua có cần thay đổi không?
25. Nếu hai quân hậu đối đầu nhau, liệu vua có cảm thấy bị áp lực không?
26. Nếu một con tốt ăn được vua, liệu nó có trở thành vua mới không?
27. Nếu bàn cờ bị xoay 90 độ giữa trận đấu, người chơi có phải đổi màu quân không?
28. Nếu một quân mã bị mắc kẹt ở góc bàn cờ, nó có thể thoát ra bằng cách nào?
29. Nếu cả hai người chơi đều quên luật nhập thành, ván cờ có còn được công nhận không?
30. Nếu một quân cờ có thể tự quyết định nước đi của mình, liệu con người còn cần chơi cờ vua không?
