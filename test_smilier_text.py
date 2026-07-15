import asyncio
import re
import json
import html
import unicodedata
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import aiohttp
import requests
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode 
from rapidfuzz import fuzz, process
from rank_bm25 import BM25Okapi
import jieba
import numpy as np


@dataclass
class VerificationResult:
    """验证结果数据类"""
    overall_score: float
    confidence_level: str
    is_authentic: bool
    details: Dict
    matched_segments: List[str]
    explanation: str


class TextNormalizer:
    """文本标准化工具类 - 解决编码、特殊字符等问题"""
    
    # 零宽字符和不可见字符
    INVISIBLE_CHARS = [
        '\u200b',  # 零宽空格
        '\u200c',  # 零宽非连接符
        '\u200d',  # 零宽连接符
        '\ufeff',  # 零宽非断空格 (BOM)
        '\u2060',  # 字连接符
        '\u180e',  # 蒙古文元音分隔符
        '\u00ad',  # 软连字符
    ]
    
    # HTML实体映射（常见的）
    HTML_ENTITIES = {
        '&nbsp;': ' ',
        '&quot;': '"',
        '&amp;': '&',
        '&lt;': '<',
        '&gt;': '>',
        '&mdash;': '—',
        '&ndash;': '–',
        '&hellip;': '…',
    }
    
    @staticmethod
    def remove_invisible_chars(text: str) -> str:
        """移除零宽和不可见字符"""
        for char in TextNormalizer.INVISIBLE_CHARS:
            text = text.replace(char, '')
        return text
    
    @staticmethod
    def decode_html_entities(text: str) -> str:
        """解码HTML实体"""
        # 先用html.unescape处理标准实体
        text = html.unescape(text)
        # 再处理自定义映射
        for entity, char in TextNormalizer.HTML_ENTITIES.items():
            text = text.replace(entity, char)
        return text
    
    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Unicode标准化：统一全角/半角、繁简体"""
        # NFD分解 + NFC重组（处理变音符号等）
        text = unicodedata.normalize('NFKC', text)
        
        # 全角转半角（数字、字母、标点）
        result = []
        for char in text:
            code = ord(char)
            # 全角ASCII范围 (0xFF01-0xFF5E) 转半角
            if 0xFF01 <= code <= 0xFF5E:
                result.append(chr(code - 0xFEE0))
            # 全角空格特殊处理
            elif code == 0x3000:
                result.append(' ')
            else:
                result.append(char)
        
        return ''.join(result)
    
    @staticmethod
    def smart_punctuation_removal(text: str, preserve_sentence_boundaries: bool = False) -> str:
        """
        智能标点处理：保留数字中的小数点、保留URL
        
        Args:
            preserve_sentence_boundaries: 是否保留句子边界符（用于分段）
        """
        # 保护数字中的小数点和URL
        # 1. 临时标记数字小数点
        text = re.sub(r'(\d)\.(\d)', r'\1<DECIMAL>\2', text)
        
        # 2. 临时标记URL
        text = re.sub(r'(https?://[^\s]+)', r'<URL>\1<URL>', text)
        
        # 3. 如果需要保留句子边界，先标记
        if preserve_sentence_boundaries:
            text = re.sub(r'([。！？\.!\?])', r'<SENT>\1<SENT>', text)
        
        # 4. 移除标点（中英文）
        text = re.sub(r'[，；：、""''（）【】《》\,\;\:\"\'\(\)\[\]<>…—\-_]', ' ', text)
        
        # 5. 恢复保护的内容
        text = text.replace('<DECIMAL>', '.')
        text = re.sub(r'<URL>(.*?)<URL>', r'\1', text)
        
        if preserve_sentence_boundaries:
            text = re.sub(r'<SENT>(.*?)<SENT>', r'\1', text)
        else:
            # 如果不保留，也删掉句子边界符
            text = re.sub(r'[。！？\.!\?]', ' ', text)
        
        return text
    
    @staticmethod
    def deduplicate_whitespace(text: str) -> str:
        """去重空白字符：多空格、制表符、换行等"""
        # 统一所有空白字符为单个空格
        text = re.sub(r'[\s\u3000]+', ' ', text)
        return text.strip()
    
    @staticmethod
    def remove_redundant_content(text: str) -> str:
        """去除冗余内容：重复句子、导航菜单等"""
        lines = text.split('\n')
        
        # 去除过短的行（可能是菜单、按钮文本）
        lines = [line for line in lines if len(line.strip()) > 10]
        
        # 去除重复行（精确去重）
        seen = set()
        unique_lines = []
        for line in lines:
            line_key = line.strip().lower()
            if line_key and line_key not in seen:
                seen.add(line_key)
                unique_lines.append(line)
        
        return '\n'.join(unique_lines)
    
    @classmethod
    def full_normalize(cls, text: str, remove_punctuation: bool = True, 
                      preserve_sentence_boundaries: bool = False) -> str:
        """
        完整标准化流水线
        
        Args:
            text: 输入文本
            remove_punctuation: 是否移除标点
            preserve_sentence_boundaries: 是否保留句子边界符（用于后续分段）
        """
        if not text:
            return ""
        
        # 1. 解码HTML实体
        text = cls.decode_html_entities(text)
        
        # 2. 移除不可见字符
        text = cls.remove_invisible_chars(text)
        
        # 3. Unicode标准化（全角转半角）
        text = cls.normalize_unicode(text)
        
        # 4. 智能标点处理
        if remove_punctuation:
            text = cls.smart_punctuation_removal(text, preserve_sentence_boundaries)
        
        # 5. 去重空白
        text = cls.deduplicate_whitespace(text)
        
        # 6. 转小写（根据需要）
        text = text.lower()
        
        return text


class ContentVerifier:
    """内容真实性验证器（优化版）"""
    
    def __init__(self, vector_api_url: str = "http://118.193.102.217:58910/similarity"):
        self.vector_api_url = vector_api_url
        self.normalizer = TextNormalizer()
        
        # 权重配置
        self.weights = {
            'exact_match': 0.25,
            'fuzzy_match': 0.25,
            'bm25_score': 0.10,
            'semantic_similarity': 0.40
        }
        
        # 阈值配置
        self.thresholds = {
            'high_confidence': 80,
            'medium_confidence': 60,
            'low_confidence': 50
        }
        
        # 缓存：分词结果
        self._jieba_cache = {}
        
    @lru_cache(maxsize=1024)
    def preprocess_text(self, text: str, for_segmentation: bool = False) -> str:
        """
        优化的文本预处理（带缓存）
        
        Args:
            text: 输入文本
            for_segmentation: 是否用于分段（保留句子边界）
        """
        return self.normalizer.full_normalize(
            text, 
            remove_punctuation=True,
            preserve_sentence_boundaries=for_segmentation
        )
    
    def smart_segment_text(self, text: str, target_length: int = 50, 
                          already_preprocessed: bool = False) -> List[str]:
        """
        智能分段：优先按句子边界切分，避免破坏语义
        
        Args:
            text: 输入文本
            target_length: 目标段落长度（字符）
            already_preprocessed: 文本是否已预处理（避免重复处理）
        """
        # 如果文本已预处理且没有句子边界，需要特殊处理
        if already_preprocessed:
            # 按空格和长度切分
            words = text.split()
            if not words:
                return [text] if text.strip() else []
            
            segments = []
            current_segment = []
            current_length = 0
            
            for word in words:
                word_len = len(word)
                if current_length + word_len <= target_length:
                    current_segment.append(word)
                    current_length += word_len + 1  # +1 for space
                else:
                    if current_segment:
                        segments.append(' '.join(current_segment))
                    current_segment = [word]
                    current_length = word_len
            
            if current_segment:
                segments.append(' '.join(current_segment))
            
            return segments if segments else [text]
        
        # 未预处理的文本：按句子分割
        sentences = re.split(r'[。！？\.!\?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return [text] if text.strip() else []
        
        segments = []
        current_segment = ""
        
        for sentence in sentences:
            # 如果当前段落+新句子不超过目标长度，合并
            if len(current_segment) + len(sentence) <= target_length * 1.5:
                current_segment += sentence + " "
            else:
                # 保存当前段落，开始新段落
                if current_segment:
                    segments.append(current_segment.strip())
                current_segment = sentence + " "
        
        # 添加最后一段
        if current_segment:
            segments.append(current_segment.strip())
        
        return segments if segments else [text]
    
    # ============ 第1层：精确匹配（优化版）============
    def exact_match_score(self, claim: str, webpage: str) -> Tuple[float, List[str]]:
        """
        优化的精确匹配：
        1. 多粒度匹配（全文、句子、短语）
        2. 记录匹配位置，避免重复计数
        """
        claim_clean = self.preprocess_text(claim)
        webpage_clean = self.preprocess_text(webpage)
        
        matched_segments = []
        
        # 1. 完整匹配
        if claim_clean in webpage_clean:
            return 100.0, [claim[:200]]  # 返回原文前200字符
        
        # 2. 分句匹配（改进：计算覆盖率而非简单计数）
        claim_sentences = [s.strip() for s in re.split(r'[。！？\.\!\?]+', claim) if len(s.strip()) > 5]
        
        if not claim_sentences:
            return 0.0, []
        
        matched_chars = 0
        total_chars = sum(len(s) for s in claim_sentences)
        
        for claim_sent in claim_sentences:
            claim_sent_clean = self.preprocess_text(claim_sent)
            
            # 使用滑动窗口在网页中查找
            if claim_sent_clean in webpage_clean:
                matched_chars += len(claim_sent_clean)
                matched_segments.append(claim_sent[:100])
        
        # 覆盖率得分
        coverage_score = (matched_chars / total_chars * 100) if total_chars > 0 else 0
        
        return coverage_score, matched_segments
    
    # ============ 第2层：模糊匹配（优化版+修复）============
    def fuzzy_match_score(self, claim: str, webpage: str, debug: bool = False) -> float:
        """
        修复版模糊匹配：
        1. 降低score_cutoff阈值
        2. 修复分段逻辑
        3. 添加回退策略
        
        Args:
            debug: 是否打印调试信息
        """
        claim_clean = self.preprocess_text(claim)
        webpage_clean = self.preprocess_text(webpage)
        
        claim_len = len(claim_clean)
        webpage_len = len(webpage_clean)
        
        if debug:
            print(f"\n[FUZZY DEBUG] Claim长度: {claim_len}, Webpage长度: {webpage_len}")
            print(f"[FUZZY DEBUG] Claim预览: {claim_clean[:100]}...")
            print(f"[FUZZY DEBUG] Webpage预览: {webpage_clean[:100]}...")
        
        # 边界检查
        if not claim_clean or not webpage_clean:
            if debug:
                print(f"[FUZZY DEBUG] 文本为空，返回0")
            return 0.0
        
        # 长度过滤：如果网页太短
        if webpage_len < claim_len * 0.3:  # 降低阈值从0.5到0.3
            if debug:
                print(f"[FUZZY DEBUG] 网页太短，返回0")
            return 0.0
        
        # 短文本策略
        if claim_len < 100:
            # 使用已预处理的文本分段
            segments = self.smart_segment_text(
                webpage_clean, 
                target_length=max(claim_len * 2, 50),
                already_preprocessed=True  # 关键：标记已预处理
            )
            
            if debug:
                print(f"[FUZZY DEBUG] 短文本模式，生成{len(segments)}个分段")
                if segments:
                    print(f"[FUZZY DEBUG] 第一个分段预览: {segments[0][:50]}...")
            
            if not segments:
                if debug:
                    print(f"[FUZZY DEBUG] 分段为空，使用整个网页")
                segments = [webpage_clean]
            
            # 方法1：使用extractOne（推荐的scorer）
            best_match = process.extractOne(
                claim_clean, 
                segments, 
                scorer=fuzz.token_sort_ratio,
                score_cutoff=20  # 大幅降低阈值
            )
            
            if best_match:
                if debug:
                    print(f"[FUZZY DEBUG] token_sort_ratio最佳匹配: {best_match[1]}")
                return float(best_match[1])
            
            # 方法2：回退到partial_ratio（更宽松）
            best_match_partial = process.extractOne(
                claim_clean,
                segments,
                scorer=fuzz.partial_ratio,
                score_cutoff=20
            )
            
            if best_match_partial:
                if debug:
                    print(f"[FUZZY DEBUG] partial_ratio最佳匹配: {best_match_partial[1]}")
                return float(best_match_partial[1])
            
            # 方法3：最后的回退 - 直接比较
            if debug:
                print(f"[FUZZY DEBUG] 使用直接比较")
            direct_score = fuzz.token_sort_ratio(claim_clean, webpage_clean)
            if debug:
                print(f"[FUZZY DEBUG] 直接比较分数: {direct_score}")
            return float(direct_score)
        
        # 长文本策略
        claim_chunks = self.smart_segment_text(
            claim_clean, 
            target_length=50,
            already_preprocessed=True
        )
        webpage_chunks = self.smart_segment_text(
            webpage_clean, 
            target_length=100,
            already_preprocessed=True
        )
        
        if debug:
            print(f"[FUZZY DEBUG] 长文本模式：claim分{len(claim_chunks)}块，webpage分{len(webpage_chunks)}块")
        
        if not claim_chunks or not webpage_chunks:
            if debug:
                print(f"[FUZZY DEBUG] 分块失败，使用直接比较")
            return float(fuzz.token_sort_ratio(claim_clean, webpage_clean))
        
        chunk_scores = []
        for i, claim_chunk in enumerate(claim_chunks):
            best_match = process.extractOne(
                claim_chunk,
                webpage_chunks,
                scorer=fuzz.token_sort_ratio,
                score_cutoff=20  # 降低阈值
            )
            if best_match:
                chunk_scores.append(best_match[1])
                if debug:
                    print(f"[FUZZY DEBUG] 块{i}匹配分数: {best_match[1]}")
        
        if debug:
            print(f"[FUZZY DEBUG] 收集到{len(chunk_scores)}个块分数: {chunk_scores}")
        
        # 加权平均
        if chunk_scores:
            chunk_scores.sort(reverse=True)
            top_half = chunk_scores[:max(len(chunk_scores)//2, 1)]
            bottom_half = chunk_scores[len(chunk_scores)//2:]
            
            if bottom_half:
                score = np.mean(top_half) * 0.7 + np.mean(bottom_half) * 0.3
            else:
                score = np.mean(top_half)
            
            if debug:
                print(f"[FUZZY DEBUG] 最终加权分数: {score}")
            return float(score)
        
        # 最终回退
        if debug:
            print(f"[FUZZY DEBUG] 没有块分数，使用直接比较")
        return float(fuzz.token_sort_ratio(claim_clean, webpage_clean))
    
    # ============ 第3层：BM25检索（优化版）============
    def _cached_jieba_cut(self, text: str) -> List[str]:
        """带缓存的分词"""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash not in self._jieba_cache:
            self._jieba_cache[text_hash] = list(jieba.cut(text))
        return self._jieba_cache[text_hash]
    
    def bm25_score(self, claim: str, webpage: str) -> Tuple[float, List[str]]:
        """
        优化策略：
        1. 智能分段（按段落+句子边界）
        2. 缓存分词结果
        3. 过滤噪音段落
        4. 改进分数归一化
        """
        # 分词（使用缓存）
        claim_tokens = self._cached_jieba_cut(claim)
        
        # 智能分段：先按段落，再按句子
        paragraphs = []
        
        # 按双换行分段
        raw_paragraphs = [p.strip() for p in re.split(r'\n\n+', webpage)]
        
        for para in raw_paragraphs:
            # 过滤过短段落（可能是导航、页脚）
            if len(para) < 20:
                continue
            
            # 如果段落过长，按句子拆分
            if len(para) > 500:
                sentences = re.split(r'[。！？\.\!\?]+', para)
                paragraphs.extend([s.strip() for s in sentences if len(s.strip()) > 20])
            else:
                paragraphs.append(para)
        
        if not paragraphs:
            return 0.0, []
        
        # 对每个段落分词（使用缓存）
        tokenized_corpus = [self._cached_jieba_cut(p) for p in paragraphs]
        
        # 构建BM25索引
        bm25 = BM25Okapi(tokenized_corpus)
        
        # 检索
        scores = bm25.get_scores(claim_tokens)
        
        # 找出最相关的段落（top 3）
        top_indices = np.argsort(scores)[-3:][::-1]
        top_paragraphs = [paragraphs[i] for i in top_indices if i < len(paragraphs)]
        
        # 改进的分数归一化：使用sigmoid函数
        max_score = scores.max() if len(scores) > 0 else 0
        
        # BM25分数通常在0-30范围，使用sigmoid平滑映射到0-100
        normalized_score = 100 / (1 + np.exp(-(max_score - 10) / 3))
        
        return normalized_score, top_paragraphs
    
    # ============ 第4层：语义向量相似度（优化版）============
    async def semantic_similarity_score_async(self, claim: str, relevant_paragraphs: List[str]) -> float:
        """
        异步并发调用向量API（优化版）
        
        优化点：
        1. 并发请求（asyncio）
        2. 超时控制
        3. 错误降级
        """
        if not relevant_paragraphs:
            return 0.0
        
        try:
            async with aiohttp.ClientSession() as session:
                tasks = []
                
                # 只比较前3个最相关段落
                for para in relevant_paragraphs[:3]:
                    data = {
                        "text1": claim,
                        "text2": para
                    }
                    
                    task = self._fetch_similarity(session, data)
                    tasks.append(task)
                
                # 并发执行
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # 收集成功的结果
                similarities = []
                for result in results:
                    if isinstance(result, (int, float)) and result > 0:
                        similarities.append(result)
                
                return max(similarities) * 100 if similarities else 0.0
                
        except Exception as e:
            print(f"向量相似度计算失败: {e}")
            return 0.0
    
    async def _fetch_similarity(self, session: aiohttp.ClientSession, data: dict) -> float:
        """单次API调用"""
        try:
            async with session.post(
                self.vector_api_url,
                json=data,
                timeout=aiohttp.ClientTimeout(total=5)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get('similarity', result.get('similarity_score', 0))
                return 0.0
        except:
            return 0.0
    
    def semantic_similarity_score(self, claim: str, relevant_paragraphs: List[str]) -> float:
        """同步版本（兼容旧代码）"""
        if not relevant_paragraphs:
            return 0.0
        
        try:
            similarities = []
            for para in relevant_paragraphs[:3]:
                data = {"text1": claim, "text2": para}
                response = requests.post(
                    self.vector_api_url,
                    json=data,
                    headers={"Content-Type": "application/json"},
                    timeout=5
                )
                
                if response.status_code == 200:
                    result = response.json()
                    similarity = result.get('similarity', result.get('similarity_score', 0))
                    similarities.append(similarity)
            
            return max(similarities) * 100 if similarities else 0.0
            
        except Exception as e:
            print(f"向量相似度计算失败: {e}")
            return 0.0
    
    # ============ 综合验证（优化版）============
    async def verify(self, claim: str, webpage: str, use_vector_api: bool = True, async_mode: bool = False) -> VerificationResult:
        """
        综合验证（支持异步模式）
        
        Args:
            claim: 待验证的声明
            webpage: 网页内容
            use_vector_api: 是否使用向量API
            async_mode: 是否使用异步并发模式
        """
        # 预处理：去除冗余内容
        webpage = self.normalizer.remove_redundant_content(webpage)
        
        # 1. 精确匹配
        exact_score, exact_matches = self.exact_match_score(claim, webpage)
        
        # 2. 模糊匹配
        fuzzy_score = self.fuzzy_match_score(claim, webpage)
        
        # 3. BM25检索
        bm25_score, relevant_paragraphs = self.bm25_score(claim, webpage)
        
        # 4. 语义相似度
        if use_vector_api:
            if async_mode:
                semantic_score = await self.semantic_similarity_score_async(claim, relevant_paragraphs)
            else:
                semantic_score = self.semantic_similarity_score(claim, relevant_paragraphs)
        else:
            semantic_score = 0
            # 调整权重
            self.weights = {
                'exact_match': 0.35,
                'fuzzy_match': 0.30,
                'bm25_score': 0.35,
                'semantic_similarity': 0.0
            }
        
        # 加权计算总分
        overall_score = (
            exact_score * self.weights['exact_match'] +
            fuzzy_score * self.weights['fuzzy_match'] +
            bm25_score * self.weights['bm25_score'] +
            semantic_score * self.weights['semantic_similarity']
        )
        
        # 判定置信度
        if overall_score >= self.thresholds['high_confidence']:
            confidence = "HIGH"
            is_authentic = True
            explanation = "内容与网页高度匹配，真实性极高"
        elif overall_score >= self.thresholds['medium_confidence']:
            confidence = "MEDIUM"
            is_authentic = True
            explanation = "内容与网页较好匹配，真实性较高"
        elif overall_score >= self.thresholds['low_confidence']:
            confidence = "LOW"
            is_authentic = False
            explanation = "内容与网页部分匹配，真实性存疑"
        else:
            confidence = "NONE"
            is_authentic = False
            explanation = "内容与网页几乎无匹配，真实性极低"
        
        # 合并所有匹配片段
        all_matches = exact_matches + relevant_paragraphs[:2]
        
        return VerificationResult(
            overall_score=round(overall_score, 2),
            confidence_level=confidence,
            is_authentic=is_authentic,
            details={
                'exact_match': round(exact_score, 2),
                'fuzzy_match': round(fuzzy_score, 2),
                'bm25_score': round(bm25_score, 2),
                'semantic_similarity': round(semantic_score, 2)
            },
            matched_segments=all_matches,
            explanation=explanation
        )
    
    def print_result(self, result: VerificationResult):
        """美化输出验证结果"""
        print("\n" + "="*70)
        print("📊 内容真实性验证报告")
        print("="*70)
        print(f"\n✨ 综合评分: {result.overall_score}/100")
        print(f"🎯 置信度: {result.confidence_level}")
        print(f"✅ 真实性判定: {'通过' if result.is_authentic else '不通过'}")
        print(f"📝 说明: {result.explanation}")
        
        print("\n📈 分项得分:")
        for key, value in result.details.items():
            print(f"  - {key}: {value}/100")
        
        if result.matched_segments:
            print(f"\n🔍 匹配片段 (前3个):")
            for i, segment in enumerate(result.matched_segments[:3], 1):
                preview = segment[:100] + "..." if len(segment) > 100 else segment
                print(f"  {i}. {preview}")
        
        print("="*70 + "\n")

# ============ 完整使用示例 ============
async def main():
    """完整演示：爬取网页 + 内容验证"""

    # 初始化验证器
    verifier = ContentVerifier(vector_api_url="http://118.193.102.217:58910/similarity")

    # 测试案例（这里用不存在的网址来测试异常分支）
    test_url = "https://zhuanlan.zhihu.com/p/1927370753025745524"

    # 待验证的声明（实际使用中由用户提供）
    claim_text = """
不管是编码复杂度，还是编译耗时，模板元编程都明显处于劣势。在把 100 改成 1000 时，模板元编程的代码直接就把 Clang 和 MSVC 干趴下了，而 GCC 也需要使用 -ftemplate-depth 命令行选项来增大模板深度才行。而使用 constexpr 函数，三大主流编译器计算到 10000 都轻轻松松。考虑到 C++20 里我们可以在编译期使用各种算法和视图，constexpr 函数的优势就更加明显了。
    """

    print(f"🌐 正在爬取网页: {test_url}")

    # 爬取网页
    browser_cfg = BrowserConfig(browser_type="chromium", headless=True, verbose=False)
    run_cfg = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        try:
            result = await crawler.arun(url=test_url, config=run_cfg)

            # 🧩 如果爬取失败
            if not result.success:
                print(f"❌ 网页爬取失败: {result.error_message or '未知错误'}")
                print("🔁 返回错误标记: -404（原网站404）")

                # 构造一个虚拟结果对象
                failed_result = VerificationResult(
                    overall_score=-404,
                    confidence_level="NONE",
                    is_authentic=False,
                    details={
                        'exact_match': 0,
                        'fuzzy_match': 0,
                        'bm25_score': 0,
                        'semantic_similarity': 0
                    },
                    matched_segments=[],
                    explanation="网页请求失败，原网站404或无法访问"
                )

                # 直接输出结果，不进入验证流程
                verifier.print_result(failed_result)
                return  # ✅ 直接返回，停止执行后续验证

            # ✅ 网页爬取成功，继续验证
            print(f"✅ 网页爬取成功\n")

            verification_result = await verifier.verify(
                claim=claim_text,
                webpage=result.markdown,
                use_vector_api=True  # 如果向量API不可用，设为False
            )

            # 输出验证结果
            verifier.print_result(verification_result)
            print(f'verification_result: {verification_result.overall_score}')

            # 程序化判断
            if verification_result.is_authentic:
                print("✅ 数据可信，可以进入下一步流程")
            else:
                print("❌ 数据存疑，建议人工复核")

        except Exception as e:
            print(f"🚨 爬取或验证过程中发生异常: {e}")
            print("🔁 返回错误标记: -404（请求异常）")

            failed_result = VerificationResult(
                overall_score=-404,
                confidence_level="NONE",
                is_authentic=False,
                details={
                    'exact_match': 0,
                    'fuzzy_match': 0,
                    'bm25_score': 0,
                    'semantic_similarity': 0
                },
                matched_segments=[],
                explanation=f"程序异常或网站无法访问: {e}"
            )

            verifier.print_result(failed_result)



if __name__ == "__main__":
    asyncio.run(main())