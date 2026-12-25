import asyncio
from pathlib import Path
from autogen_core import CancellationToken
from autogen_core.code_executor import CodeBlock
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

CSV = "superstore.csv"  # your filename inside workdir

async def main():
    work_dir = Path("workdir").resolve()
    async with DockerCommandLineCodeExecutor(
        image="amancevice/pandas:2.2.2", work_dir=work_dir
    ) as executor:
        code = (
            "import pandas as pd\n"
            f"df = pd.read_csv('{CSV}', encoding='latin-1')\n"
            "print(df.head())\n"
        )
        result = await executor.execute_code_blocks(
            [CodeBlock(language="python", code=code)],
            cancellation_token=CancellationToken(),
        )
        print("Exit code:", result.exit_code)
        print(result.output)

asyncio.run(main())