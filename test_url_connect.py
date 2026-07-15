import asyncio
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode


async def check_and_crawl_url(url: str) -> dict:
    """
    检查URL的状态并返回网页内容
    
    参数:
        url: 要爬取的网页URL
        
    返回:
        dict: 包含状态和内容的字典
            - status: "success" 或 "error"
            - message: 状态消息
            - markdown: Markdown格式的网页内容（仅成功时）
            - http_status: HTTP状态码（如果可用）
    """
    
    # 1. 配置浏览器
    browser_cfg = BrowserConfig(
        browser_type="chromium",  # 使用Chromium浏览器
        headless=True,            # 无头模式
        verbose=False             # 不显示详细日志
    )
    
    # 2. 配置爬取参数
    run_cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,  # 绕过缓存，实时获取
        word_count_threshold=0,       # 不过滤任何内容
    )
    
    try:
        # 3. 使用AsyncWebCrawler进行爬取
        async with AsyncWebCrawler(config=browser_cfg) as crawler:
            result = await crawler.arun(url=url, config=run_cfg)
            
            # 4. 检查爬取结果
            if result.success:
                return {
                    "status": "success",
                    "message": "网页爬取成功",
                    "markdown": result.markdown,
                    "url": result.url,  # 最终URL（可能重定向）
                    "html_length": len(result.html)
                }
            else:
                # 爬取失败，返回错误信息
                error_msg = result.error_message or "未知错误"
                
                # 检查是否是404或其他HTTP错误
                if "404" in error_msg or "Not Found" in error_msg:
                    return {
                        "status": "error",
                        "message": "无效网站: 404 页面未找到",
                        "error": error_msg
                    }
                elif "timeout" in error_msg.lower():
                    return {
                        "status": "error",
                        "message": "无效网站: 请求超时",
                        "error": error_msg
                    }
                elif "connection" in error_msg.lower():
                    return {
                        "status": "error",
                        "message": "无效网站: 连接失败",
                        "error": error_msg
                    }
                else:
                    return {
                        "status": "error",
                        "message": f"无效网站: {error_msg}",
                        "error": error_msg
                    }
                    
    except Exception as e:
        # 捕获任何异常
        return {
            "status": "error",
            "message": f"无效网站: {str(e)}",
            "error": str(e)
        }


async def main():
    """
    示例：测试多个URL
    """
    test_urls = [
        "https://blog.csdn.net/sitebus/article/details/104849817",  # 正常网站
        "https://httpstat.us/404",  # 404测试
        "https://this-site-does-not-exist-12345.com",  # 不存在的域名
    ]
    
    for url in test_urls:
        print(f"\n{'='*60}")
        print(f"正在检查: {url}")
        print(f"{'='*60}")
        
        result = await check_and_crawl_url(url)
        
        if result["status"] == "success":
            print(f"✓ 状态: {result['message']}")
            print(f"  最终URL: {result['url']}")
            print(f"  HTML长度: {result['html_length']} 字符")
            print(f"  Markdown内容预览（前200字符）:")
            print(f"  {result['markdown']}...")
        else:
            print(f"✗ 状态: {result['message']}")
            print(f"  错误详情: {result['error']}")


if __name__ == "__main__":
    # 运行示例
    asyncio.run(main())
    
    # 单独使用示例:
    # result = asyncio.run(check_and_crawl_url("https://example.com"))
    # if result["status"] == "success":
    #     print(result["markdown"])
    # else:
    #     print(result["message"])