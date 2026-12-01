import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="https://f0ed3de08aba422c5f643bd8bca4294c.r2.cloudflarestorage.com",
    aws_access_key_id="283ae45606ce21af9c3b35eaf4c54ede",
    aws_secret_access_key="d6ad4de1d8b527a056801a42799cde94b5dab5195c400e8d1352587ba430d5b4",
    region_name="auto",
)

bucket_name = "coc"
local_file_path = "D:/image/壁纸/background.png"
object_key = "images/head.png"  # 文件在桶中的路径（可包含目录）

s3.upload_file(local_file_path, bucket_name, object_key)

print("✅ 上传成功！")
print(f"访问地址：https://pub-b4f8fd3f376549768a51697ef6e36140.r2.dev/{object_key}")
