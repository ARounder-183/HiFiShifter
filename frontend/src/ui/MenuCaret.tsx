/**
 * 「这枚按钮还有右键菜单」的右下角三角。
 *
 * 形状、位置、透明度只在这里定义一次；图标按钮与文字选项按钮共用同一个原子，
 * 因此两个工具条里的记号不会分叉。
 */
import { Box } from "@radix-ui/themes";

export function MenuCaret() {
    return (
        <Box
            data-hs-menu-caret="1"
            aria-hidden="true"
            style={{
                position: "absolute",
                right: -1,
                bottom: -1,
                width: 6,
                height: 6,
                opacity: 0.7,
            }}
        >
            <svg width="6" height="6" viewBox="0 0 6 6" fill="none">
                <path d="M0 6L6 0V6Z" fill="currentColor" />
            </svg>
        </Box>
    );
}
