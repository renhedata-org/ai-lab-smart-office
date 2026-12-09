import { Activity, KeyRound, LockKeyhole, UserRound } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Alert, AlertDescription, AlertIcon } from "@/components/motion/alert";
import { StatefulButton } from "@/components/motion/button/stateful";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import { Input } from "@/components/motion/input";
import { api, UnauthorizedError } from "@/lib/api";

interface LoginScreenProps {
  onSuccess: () => Promise<void>;
}

export function LoginScreen({ onSuccess }: LoginScreenProps) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await api.login(username.trim(), password);
      await onSuccess();
    } catch (err) {
      if (err instanceof UnauthorizedError) setError("账号或密码错误");
      else setError(err instanceof Error ? err.message : "登录失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="relative flex min-h-dvh items-center justify-center overflow-hidden bg-background px-4 py-10">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute left-1/2 top-[-12rem] size-[36rem] -translate-x-1/2 rounded-full bg-primary/10 blur-3xl"
      />

      <div className="relative flex w-full max-w-sm flex-col items-center gap-6">
        <div className="flex flex-col items-center gap-3 text-center">
          <span className="grid size-12 place-items-center rounded-2xl bg-primary text-primary-foreground shadow-lg shadow-primary/20">
            <Activity className="size-6" />
          </span>
          <div className="space-y-1">
            <h1 className="text-xl font-semibold tracking-tight text-foreground">
              智慧办公室 AI 中枢
            </h1>
            <p className="text-sm text-muted-foreground">
              在岗统计、语音转写与 AI 纪要，一处统一管理
            </p>
          </div>
        </div>

        <Card className="w-full shadow-xl shadow-foreground/5">
          <CardHeader>
            <CardTitle as="h2">管理员登录</CardTitle>
            <CardDescription>请输入账号与访问密码以继续</CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmit} className="space-y-4">
              <Input
                id="login-username"
                name="username"
                label="账号"
                value={username}
                onChange={(v) => {
                  setUsername(v);
                  if (error) setError("");
                }}
                leftIcon={<UserRound />}
                autoComplete="username"
                error={Boolean(error)}
                required
              />
              <Input
                id="login-password"
                name="password"
                type="password"
                label="访问密码"
                placeholder="请输入管理员密码"
                value={password}
                onChange={(v) => {
                  setPassword(v);
                  if (error) setError("");
                }}
                leftIcon={<KeyRound />}
                autoComplete="current-password"
                error={Boolean(error)}
                required
              />
              {error && (
                <Alert variant="destructive">
                  <AlertIcon />
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}
              <StatefulButton
                type="submit"
                state={loading ? "loading" : "idle"}
                loadingText="正在验证..."
                icon={<LockKeyhole className="size-4" />}
                className="w-full"
              >
                登录
              </StatefulButton>
            </form>
          </CardContent>
          <CardFooter className="justify-center text-xs text-muted-foreground">
            本地部署 · 仅限授权人员访问
          </CardFooter>
        </Card>
      </div>
    </div>
  );
}
