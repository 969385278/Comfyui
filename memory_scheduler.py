import torch
import gc

class MemorySchedulerNode:
    """
    显存卸载与调度器节点：强行清空 Python 垃圾回收器和 PyTorch 的 CUDA 缓存
    """
    
    def __init__(self):
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 接收任意输入，确保它能像寄生虫一样挂在工作流的最后一步
                "trigger_input": ("*", {}), 
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("cleanup_log",)
    
    FUNCTION = "execute_cleanup"
    CATEGORY = "AIGC_Optimization/Memory"
    
    # 赋予强制结算特权
    OUTPUT_NODE = True

    def execute_cleanup(self, trigger_input):
        if torch.cuda.is_available():
            # 1. 记录清理前，PyTorch 霸占的显存缓存 (GB)
            cache_before = torch.cuda.memory_reserved() / (1024 ** 3)
            
            # 2. 刺客动手
            ram_freed = gc.collect()
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()
            
            # 3. 记录清理后，剩下的显存缓存 (GB)
            cache_after = torch.cuda.memory_reserved() / (1024 ** 3)
            
            # 4. 计算战果
            freed_vram = cache_before - cache_after
            log_text = f"🧹 [Memory Assassin] 斩杀废弃对象: {ram_freed}个 | 🩸 强行夺回显存: {freed_vram:.2f} GB!"
        else:
            log_text = "未检测到 CUDA 设备"
            
        # 用显眼的黄色高亮打印
        print(f"\033[93m{log_text}\033[0m")
        return (log_text,)

# 注册节点
NODE_CLASS_MAPPINGS = {
    "MemorySchedulerNode": MemorySchedulerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MemorySchedulerNode": "🧹 强制显存回收刺客"
}