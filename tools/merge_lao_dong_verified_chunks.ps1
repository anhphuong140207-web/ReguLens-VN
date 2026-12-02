$ErrorActionPreference = 'Stop'
$path = 'D:\RAG\data\survey\ocr_draft_corpus_VBHN18_2026_BO_LUAT_LAO_DONG.jsonl'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
Copy-Item -LiteralPath $path -Destination "$path.before_verified_merge_$stamp.bak" -Force

$chunks = @(
  [ordered]@{
    chunk_id='lao_dong_0005'; source_pdf='VBHN18_2026_BO_LUAT_LAO_DONG.pdf'; page_start=2; page_end=2; chapter='Chương I'; section=$null; article='Điều 3. Giải thích từ ngữ'; appendix=$null; form=$null
    content="Điều`n3. Giải thích từ ngữ Trong Bộ luật này, các từ ngữ dưới đây được hiểu như sau:`n1. Người lao động là người làm việc cho người sử dụng lao động theo thỏa thuận, được trả lương và chịu sự quản lý, điều hành, giám sát của người sử dụng lao động. Độ tuổi lao động tối thiểu của người lao động là đủ 15 tuổi, trừ trường hợp quy định tại Mục 1 Chương XI của Bộ luật này.`n2. Người sử dụng lao động là doanh nghiệp, cơ quan, tổ chức, hợp tác xã, hộ gia đình, cá nhân có thuê mướn, sử dụng người lao động làm việc cho mình theo thỏa thuận; trường hợp người sử dụng lao động là cá nhân thì phải có năng lực hành vi dân sự đầy đủ.`n3. Tổ chức đại diện người lao động tại cơ sở là tổ chức được thành lập trên cơ sở tự nguyện của người lao động tại một đơn vị sử dụng lao động nhằm mục đích bảo vệ quyền và lợi ích hợp pháp, chính đáng của người lao động trong quan hệ lao động thông qua thương lượng tập thể hoặc các hình thức khác theo quy định của pháp luật về lao động. Tổ chức đại diện người lao động tại cơ sở bao gồm công đoàn cơ sở và tổ chức của người lao động tại doanh nghiệp.`n4. Tổ chức đại diện người sử dụng lao động là tổ chức được thành lập hợp pháp, đại diện và bảo vệ quyền, lợi ích hợp pháp của người sử dụng lao động trong quan hệ lao động.`n5. Quan hệ lao động là quan hệ xã hội phát sinh trong việc thuê mướn, sử dụng lao động, trả lương giữa người lao động, người sử dụng lao động, các tổ chức đại diện của các bên, cơ quan nhà nước có thẩm quyền. Quan hệ lao động bao gồm quan hệ lao động cá nhân và quan hệ lao động tập thể.`n6. Người làm việc không có quan hệ lao động là người làm việc không trên cơ sở thuê mướn bằng hợp đồng lao động.`n7. Cưỡng bức lao động là việc dùng vũ lực, đe dọa dùng vũ lực hoặc các thủ đoạn khác để ép buộc người lao động phải làm việc trái ý muốn của họ."
    token_count_estimate=667; needs_review=$false
  },
  [ordered]@{
    chunk_id='lao_dong_0006'; source_pdf='VBHN18_2026_BO_LUAT_LAO_DONG.pdf'; page_start=3; page_end=3; chapter='Chương I'; section=$null; article='Điều 3. Giải thích từ ngữ'; appendix=$null; form=$null
    content="8. Phân biệt đối xử trong lao động là hành vi phân biệt, loại trừ hoặc ưu tiên dựa trên chủng tộc, màu da, nguồn gốc quốc gia hoặc nguồn gốc xã hội, dân tộc, giới tính, độ tuổi, tình trạng thai sản, tình trạng hôn nhân, tôn giáo, tín ngưỡng, chính kiến, khuyết tật, trách nhiệm gia đình hoặc trên cơ sở tình trạng nhiễm HIV hoặc vì lý do thành lập, gia nhập và hoạt động công đoàn, tổ chức của người lao động tại doanh nghiệp có tác động làm ảnh hưởng đến bình đẳng về cơ hội việc làm hoặc nghề nghiệp. Việc phân biệt, loại trừ hoặc ưu tiên xuất phát từ yêu cầu đặc thù của công việc và các hành vi duy trì, bảo vệ việc làm cho người lao động dễ bị tổn thương thì không bị xem là phân biệt đối xử.`n9. Quấy rối tình dục tại nơi làm việc là hành vi có tính chất tình dục của bất kỳ người nào đối với người khác tại nơi làm việc mà không được người đó mong muốn hoặc chấp nhận. Nơi làm việc là bất kỳ nơi nào mà người lao động thực tế làm việc theo thỏa thuận hoặc phân công của người sử dụng lao động."
    token_count_estimate=361; needs_review=$false
  },
  [ordered]@{
    chunk_id='lao_dong_0007'; source_pdf='VBHN18_2026_BO_LUAT_LAO_DONG.pdf'; page_start=3; page_end=3; chapter='Chương I'; section=$null; article='Điều 4. Chính sách của Nhà nước về lao động'; appendix=$null; form=$null
    content="Điều`n4. Chính sách của Nhà nước về lao động`n1. Bảo đảm quyền và lợi ích hợp pháp, chính đáng của người lao động, người làm việc không có quan hệ lao động; khuyến khích những thỏa thuận bảo đảm cho người lao động có điều kiện thuận lợi hơn so với quy định của pháp luật về lao động.`n2. Bảo đảm quyền và lợi ích hợp pháp của người sử dụng lao động, quản lý lao động đúng pháp luật, dân chủ, công bằng, văn minh và nâng cao trách nhiệm xã hội.`n3. Tạo điều kiện thuận lợi đối với hoạt động tạo việc làm, tự tạo việc làm, dạy nghề và học nghề để có việc làm; hoạt động sản xuất, kinh doanh thu hút nhiều lao động; áp dụng một số quy định của Bộ luật này đối với người làm việc không có quan hệ lao động.`n4. Có chính sách phát triển, phân bố nguồn nhân lực; nâng cao năng suất lao động; đào tạo, bồi dưỡng và nâng cao trình độ, kỹ năng nghề cho người lao động; hỗ trợ duy trì, chuyển đổi nghề nghiệp, việc làm cho người lao động; ưu đãi đối với người lao động có trình độ chuyên môn, kỹ thuật cao đáp ứng yêu cầu của cách mạng công nghiệp, sự nghiệp công nghiệp hóa, hiện đại hóa đất nước.`n5. Có chính sách phát triển thị trường lao động, đa dạng các hình thức kết nối cung, cầu lao động.`n6. Thúc đẩy người lao động và người sử dụng lao động đối thoại, thương lượng tập thể, xây dựng quan hệ lao động tiến bộ, hài hòa và ổn định.`n7. Bảo đảm bình đẳng giới; quy định chế độ lao động và chính sách xã hội nhằm bảo vệ lao động nữ, lao động là người khuyết tật, người lao động cao tuổi, lao động chưa thành niên."
    token_count_estimate=540; needs_review=$false
  }
)

$existing = @(Get-Content -LiteralPath $path -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$existing = @($existing | Where-Object { $_.chunk_id -notin @('lao_dong_0005','lao_dong_0006','lao_dong_0007') })

$out = New-Object System.Collections.Generic.List[string]
foreach ($row in $existing) { $out.Add(($row | ConvertTo-Json -Depth 10 -Compress)) }
foreach ($c in $chunks) {
  $row = [ordered]@{
    chunk_id=$c.chunk_id; provision_id="VBHN18_2026_BO_LUAT_LAO_DONG::$($c.chunk_id)"; document_id='VBHN18_2026_BO_LUAT_LAO_DONG'; document_number='VBHN18_2026_BO_LUAT_LAO_DONG'; document_title='VBHN18 2026 BO LUAT LAO DONG'; page_number=$c.page_start
    raw_text=$c.content; embedding_text="VBHN18 2026 BO LUAT LAO DONG`nTrang $($c.page_start)`n$($c.content)"; source_url=''; source_type='official_pdf_user_confirmed_verified_excerpt'; review_state='user_confirmed_verified_excerpt'; validity_status='unknown'; evidence_role='verified_excerpt'; ocr_source_file='VBHN18_2026_BO_LUAT_LAO_DONG.pdf'; locator="Trang $($c.page_start), $($c.article)";
    source_pdf=$c.source_pdf; page_start=$c.page_start; page_end=$c.page_end; chapter=$c.chapter; section=$c.section; article=$c.article; appendix=$c.appendix; form=$c.form; content=$c.content; token_count_estimate=$c.token_count_estimate; needs_review=$c.needs_review
  }
  $out.Add(($row | ConvertTo-Json -Depth 10 -Compress))
}
[IO.File]::WriteAllLines($path, $out, [Text.UTF8Encoding]::new($false))
Write-Output "updated=$path"
Write-Output "rows=$($out.Count)"
